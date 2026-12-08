#!/usr/bin/env python3
"""YELDA image upscaler: AI super-resolution up to 16K with Real-ESRGAN (NCNN/Vulkan).

Python drives the official Real-ESRGAN NCNN/Vulkan engine on your GPU and
finishes with a Lanczos resize to the exact target size.

Examples:
    python upscale_image_16k.py photo.jpg
    python upscale_image_16k.py photo.jpg --passes 2 --model realesrgan-x4plus-anime
    python upscale_image_16k.py photo.jpg --cpu-fallback

Windows (Python 3.11):
    py -3.11 upscale_image_16k.py photo.jpg

The first run creates a private virtual environment (.yelda-venv) with Pillow
only (no PyTorch, no CUDA) and downloads the official engine on Windows.
"""

import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv
import zipfile

ROOT = Path(__file__).resolve().parent
VENV = ROOT / '.yelda-venv'
ENGINE_DIR = ROOT / '.realesrgan-ncnn'
OFFICIAL_DOWNLOADS = (
    # Portable Windows build recommended in the official Real-ESRGAN README.
    ('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/'
     'realesrgan-ncnn-vulkan-20220424-windows.zip', None),
    # Official release from the Real-ESRGAN-ncnn-vulkan project, SHA256 published in Scoop Main.
    ('https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases/download/v0.2.0/'
     'realesrgan-ncnn-vulkan-v0.2.0-windows.zip',
     '1bbbdb12d470af80b035c773682e144c6c2f6ece9210832a289af0a48ce3fa9a'),
)
MODELS = ('realesrgan-x4plus', 'realesrgan-x4plus-anime',
          'realesrnet-x4plus', 'realesr-animevideov3')


def log(message):
    print(message, flush=True)


def venv_python():
    return VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def ensure_python_environment(argv):
    """Re-run the script inside the dedicated virtual environment. Never installs PyTorch."""
    if Path(sys.prefix).resolve() != VENV.resolve():
        if not venv_python().exists():
            log('[INIT] Creating virtual environment .yelda-venv ...')
            venv.EnvBuilder(with_pip=True).create(VENV)
        subprocess.check_call([str(venv_python()), str(Path(__file__).resolve()), *argv])
        return False
    try:
        import PIL  # noqa: F401  (presence check)
    except ImportError:
        log('[INIT] Installing Pillow only (no PyTorch)...')
        subprocess.check_call([str(venv_python()), '-m', 'pip', 'install',
                               'Pillow>=10,<13'])
    return True


def download_zip(url, target, expected_sha256=None):
    req = urllib.request.Request(url, headers={'User-Agent': 'yelda-upscaler/1.0'})
    tmp = target.with_suffix('.part')
    tmp.unlink(missing_ok=True)
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=60) as response, open(tmp, 'wb') as handle:
            total = int(response.headers.get('Content-Length', 0))
            done = 0
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total:
                    print(f'\r[DOWNLOAD] {done * 100 // total:3d} %',
                          end='', flush=True)
            if total:
                print()
        if expected_sha256 and digest.hexdigest().lower() != expected_sha256.lower():
            raise RuntimeError('SHA256 mismatch: download rejected.')
        if not zipfile.is_zipfile(tmp):
            raise RuntimeError('The download is not a valid ZIP archive.')
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def extract_trusted_zip(archive, destination):
    """Check every member path before extraction to prevent path traversal."""
    base = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            out = (base / info.filename).resolve()
            if not out.is_relative_to(base):
                raise RuntimeError('ZIP archive contains a disallowed path.')
        zf.extractall(base)


def locate_engine(root, model):
    if root.is_file():
        exe = root
        search_root = root.parent
    else:
        search_root = root
        matches = sorted(search_root.rglob('realesrgan-ncnn-vulkan.exe'))
        if not matches:
            matches = sorted(search_root.rglob('realesrgan-ncnn-vulkan'))
        if not matches:
            raise FileNotFoundError('realesrgan-ncnn-vulkan executable not found.')
        exe = matches[0]
    params = sorted(search_root.rglob(model + '.param'))
    for param in params:
        if (param.parent / (model + '.bin')).is_file():
            return exe, param.parent
    raise FileNotFoundError(f'Missing NCNN weights for {model} (.param and .bin).')


def ensure_engine(model, engine_override=None):
    if os.name != 'nt' and not engine_override:
        raise RuntimeError('Automatic engine download targets Windows. '
                           'On Linux/macOS, pass --engine PATH_TO_THE_ENGINE.')
    if engine_override:
        return locate_engine(Path(engine_override).expanduser().resolve(), model)
    try:
        return locate_engine(ENGINE_DIR, model)
    except FileNotFoundError:
        pass
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    archive = ENGINE_DIR / 'realesrgan-official.zip'
    errors = []
    for url, known_hash in OFFICIAL_DOWNLOADS:
        try:
            log('[INIT] Downloading the official NCNN/Vulkan engine ...')
            download_zip(url, archive, known_hash)
            extract_trusted_zip(archive, ENGINE_DIR)
            archive.unlink(missing_ok=True)
            return locate_engine(ENGINE_DIR, model)
        except Exception as exc:
            errors.append(f'{url}: {exc}')
            archive.unlink(missing_ok=True)
    raise RuntimeError('Could not install NCNN/Vulkan.\n' + '\n'.join(errors))


def run_gpu_once(exe, model_dir, source, dest, model, scale, tile, threads, gpu):
    cmd = [str(exe), '-i', str(source), '-o', str(dest), '-n', model,
           '-m', str(model_dir), '-s', str(scale), '-t', str(tile),
           '-j', threads, '-f', 'png']
    if gpu is not None:
        cmd += ['-g', str(gpu)]
    log(f'[GPU Vulkan] AI x{scale}, tile={tile}, threads={threads}, model={model}')
    # Stream the engine output live so GPU driver errors are visible.
    tail = []
    with subprocess.Popen(cmd, cwd=str(exe.parent), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors='replace') as proc:
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                log('  ' + line)
                tail.append(line)
                if len(tail) > 25:
                    tail.pop(0)
        code = proc.wait()
    if code != 0 or not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f'GPU engine failed (exit code {code}). ' + '\n'.join(tail[-8:]))


def gpu_upscale_with_retry(exe, model_dir, source, dest, model, scale,
                           tile, gpu):
    trials = [(tile, '1:2:2')]
    for smaller in (256, 128, 64, 32):
        if smaller != tile and (tile == 0 or smaller < tile):
            trials.append((smaller, '1:1:1'))
    failures = []
    for size, threads in trials:
        dest.unlink(missing_ok=True)
        try:
            run_gpu_once(exe, model_dir, source, dest, model, scale, size,
                         threads, gpu)
            return
        except Exception as exc:
            failures.append(str(exc))
            log('[WARN] Retrying with less GPU memory per tile...')
    raise RuntimeError('All GPU attempts failed. Check your Vulkan drivers.\n'
                       + failures[-1])


def calculate_target(width, height, long_edge):
    ratio = long_edge / max(width, height)
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def resize_and_save(source, target, desired_size):
    from PIL import Image, ImageOps
    if Image.MAX_IMAGE_PIXELS is not None and math.prod(desired_size) > 200_000_000:
        log('[WARN] Image larger than 200 MP: a lot of RAM is required.')
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im)
        if im.size != desired_size:
            log(f'[CPU] Lanczos: {im.width}x{im.height} -> '
                f'{desired_size[0]}x{desired_size[1]} (no AI at this step)')
            resized = im.resize(desired_size, Image.Resampling.LANCZOS,
                                reducing_gap=3.0)
            im.close()
            im = resized
        if im.mode not in ('RGB', 'RGBA', 'L', 'LA', 'P'):
            im = im.convert('RGB')
        # Light PNG compression to save CPU time.
        im.save(target, format='PNG', compress_level=1)
        im.close()


def process(args):
    from PIL import Image
    source = Path(args.image).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f'Image not found: {source}')
    target = (Path(args.output).expanduser().resolve() if args.output
              else source.with_name(source.stem + '_16k.png'))
    if target == source:
        raise ValueError('The output file must differ from the source file.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        width, height = im.size
    wanted = calculate_target(width, height, args.long_edge)
    ratio = max(wanted[0] / width, wanted[1] / height)
    if ratio > 8 and args.passes == 1:
        log('[INFO] Upscale above x8: --passes 2 can add detail but is much slower.')
    megapixels = math.prod(wanted) / 1e6
    log(f'[PLAN] Source {width}x{height} -> target {wanted[0]}x{wanted[1]} '
        f'({megapixels:.1f} MP).')
    log(f'[PLAN] Uncompressed RGB output: ~{megapixels * 3:.0f} MB '
        '(make sure you have enough RAM for intermediate buffers).')
    started = time.perf_counter()
    if args.cpu_only or ratio <= 1:
        log('[CPU MODE] Lanczos resize only, no AI.')
        resize_and_save(source, target, wanted)
    else:
        try:
            exe, model_dir = ensure_engine(args.model, args.engine)
            log(f'[GPU] Engine: {exe}')
            with tempfile.TemporaryDirectory(prefix='yelda_', dir=str(target.parent)) as folder:
                tempdir = Path(folder)
                first = tempdir / 'ai_pass_1.png'
                gpu_upscale_with_retry(exe, model_dir, source, first,
                                       args.model, 4, args.tile, args.gpu)
                input_resize = first
                if args.passes == 2 and ratio > 4:
                    second = tempdir / 'ai_pass_2.png'
                    gpu_upscale_with_retry(exe, model_dir, first, second,
                                           args.model, 2, args.tile, args.gpu)
                    input_resize = second
                    first.unlink(missing_ok=True)
                resize_and_save(input_resize, target, wanted)
        except Exception as exc:
            if not args.cpu_fallback:
                raise RuntimeError(f'{exc}\n\nThe CPU was NOT used in place of the GPU. '
                                   'Pass --cpu-fallback to allow a plain Lanczos resize '
                                   'without AI.') from exc
            log(f'[WARN] GPU unavailable: {exc}')
            log('[CPU FALLBACK] Lanczos only, no AI super-resolution.')
            resize_and_save(source, target, wanted)
    duration = time.perf_counter() - started
    log(f'[OK] {target} | {duration:.1f} seconds')


def main():
    parser = argparse.ArgumentParser(
        description='Upscale still images to 16K with Real-ESRGAN on any Vulkan GPU.')
    parser.add_argument('image', help='Source image: JPG, PNG, WEBP...')
    parser.add_argument('--output', help='Output PNG path (default: <name>_16k.png)')
    parser.add_argument('--long-edge', type=int, default=15360,
                        help='Long edge in pixels (default: 15360 = 16K landscape; 7680 = 8K)')
    parser.add_argument('--model', choices=MODELS, default='realesrgan-x4plus',
                        help='x4plus for photos; x4plus-anime for drawings and anime')
    parser.add_argument('--passes', type=int, choices=(1, 2), default=1,
                        help='1 = fast (x4 AI + Lanczos); 2 = more detail (x4 AI + x2 AI)')
    parser.add_argument('--tile', type=int, default=0,
                        help='GPU tile size: 0 = auto; 128 or 64 for small VRAM')
    parser.add_argument('--gpu', type=int, default=None,
                        help='Vulkan GPU index (default: engine auto-selection)')
    parser.add_argument('--engine', help='Path to an already installed NCNN engine (optional)')
    parser.add_argument('--cpu-fallback', action='store_true',
                        help='If Vulkan fails, fall back to a CPU Lanczos resize (no AI)')
    parser.add_argument('--cpu-only', action='store_true',
                        help='Lanczos resize only, no AI and no engine download')
    args = parser.parse_args()
    if args.long_edge < 128 or args.long_edge > 32768:
        parser.error('--long-edge must be between 128 and 32768')
    if args.tile != 0 and args.tile < 32:
        parser.error('--tile must be 0 or at least 32')
    source = Path(args.image).expanduser().resolve()
    if not source.is_file():
        parser.error(f'Image not found: {source}')
    if not ensure_python_environment(sys.argv[1:]):
        return
    process(args)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f'\n[ERROR] {error}', file=sys.stderr)
        sys.exit(1)

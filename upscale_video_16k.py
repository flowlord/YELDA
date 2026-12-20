#!/usr/bin/env python3
"""YELDA video upscaler: AI super-resolution up to 16K with Real-ESRGAN (NCNN/Vulkan) + FFmpeg.

Features:
  * Real-time ETA and progress, measured from the actual pipeline speed.
  * Exact frame-count chunks (no approximate seeking), encoded independently.
  * Resumable: completed chunks are kept in the work folder and reused.
  * Optional parallel GPU workers (--workers).
  * Constant frame rate output (variable frame rate sources are converted to CFR).
  * Source audio is copied losslessly into the final MKV.

Examples:
    python upscale_video_16k.py input.mp4 --workers 2
    python upscale_video_16k.py input.mp4 --long-edge 7680 --model realesr-animevideov3
    python upscale_video_16k.py input.mp4 --max-frames 60 --long-edge 3840   # quick test

Windows (Python 3.11):
    py -3.11 upscale_video_16k.py input.mp4 --workers 2

16K encoding is extreme and not supported by every codec, player or FFmpeg build.
For practical tests start with --long-edge 3840 --max-frames 30.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fractions
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import venv
import zipfile

ROOT = Path(__file__).resolve().parent
VENV = ROOT / '.yelda-venv'
ENGINE_DIR = ROOT / '.realesrgan-ncnn'
MODELS = ('realesrgan-x4plus', 'realesrnet-x4plus',
          'realesrgan-x4plus-anime', 'realesr-animevideov3')
ENGINE_URLS = (
    ('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/'
     'realesrgan-ncnn-vulkan-20220424-windows.zip', None),
    ('https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases/download/v0.2.0/'
     'realesrgan-ncnn-vulkan-v0.2.0-windows.zip',
     '1bbbdb12d470af80b035c773682e144c6c2f6ece9210832a289af0a48ce3fa9a'),
)


def say(message: str) -> None:
    print(message, flush=True)


def venv_py() -> Path:
    return VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def bootstrap(argv: list[str]) -> bool:
    """Re-run the script inside the dedicated virtual environment; return True when inside it."""
    if Path(sys.prefix).resolve() != VENV.resolve():
        if not venv_py().is_file():
            say('[INIT] Creating virtual environment .yelda-venv ...')
            venv.EnvBuilder(with_pip=True).create(VENV)
        subprocess.check_call([str(venv_py()), str(Path(__file__).resolve()), *argv])
        return False
    missing = []
    for module, pip_name in [('PIL', 'Pillow>=10,<13'),
                             ('imageio_ffmpeg', 'imageio-ffmpeg>=0.6,<1')]:
        try:
            __import__(module)
        except ImportError:
            missing.append(pip_name)
    if missing:
        say('[INIT] Dependencies: ' + ', '.join(missing))
        subprocess.check_call([str(venv_py()), '-m', 'pip', 'install', *missing])
    return True


def fetch_zip(url: str, target: Path, expected_hash: str | None) -> None:
    partial = target.with_suffix('.part')
    partial.unlink(missing_ok=True)
    digest = hashlib.sha256()
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'yelda-upscaler/1.0'})
        with urllib.request.urlopen(req, timeout=90) as response, open(partial, 'wb') as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                out.write(block)
        if expected_hash and digest.hexdigest().lower() != expected_hash:
            raise RuntimeError('SHA256 mismatch: engine archive rejected.')
        if not zipfile.is_zipfile(partial):
            raise RuntimeError('Invalid engine archive.')
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def unpack_safe(path: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            resolved = (destination / member.filename).resolve()
            if not resolved.is_relative_to(destination):
                raise RuntimeError('Illegal path inside the engine archive.')
        archive.extractall(destination)


def locate_engine(root: Path, model: str) -> tuple[Path, Path]:
    if root.is_file():
        exe = root
        folder = root.parent
    else:
        folder = root
        executable_names = ('realesrgan-ncnn-vulkan.exe', 'realesrgan-ncnn-vulkan')
        exes = sorted(p for p in folder.rglob('*') if p.name in executable_names and p.is_file())
        if not exes:
            raise FileNotFoundError('NCNN Vulkan executable not found.')
        exe = exes[0]
    for param in sorted(folder.rglob(model + '.param')):
        if (param.parent / (model + '.bin')).is_file():
            return exe, param.parent
    raise FileNotFoundError(f'Model weights for {model} not found.')


def engine_for(model: str, path_override: str | None) -> tuple[Path, Path]:
    if path_override:
        return locate_engine(Path(path_override).expanduser().resolve(), model)
    try:
        return locate_engine(ENGINE_DIR, model)
    except FileNotFoundError:
        pass
    if os.name != 'nt':
        raise RuntimeError('On Linux/macOS, install NCNN yourself and pass --engine.')
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = ENGINE_DIR / 'ncnn_official.zip'
    failures = []
    for url, expected_hash in ENGINE_URLS:
        try:
            say('[INIT] Downloading the official NCNN Vulkan engine ...')
            fetch_zip(url, archive_path, expected_hash)
            unpack_safe(archive_path, ENGINE_DIR)
            archive_path.unlink(missing_ok=True)
            return locate_engine(ENGINE_DIR, model)
        except Exception as err:
            failures.append(str(err))
            archive_path.unlink(missing_ok=True)
    raise RuntimeError('Could not install NCNN Vulkan: ' + '; '.join(failures))


def encoder_available(ffmpeg: str, codec: str) -> bool:
    needed = {'vp9': 'libvpx-vp9', 'ffv1': 'ffv1',
              'hevc_nvenc': 'hevc_nvenc'}[codec]
    result = subprocess.run([ffmpeg, '-hide_banner', '-encoders'],
                            text=True, capture_output=True, check=True)
    return any(line.split()[1:2] == [needed]
               for line in result.stdout.splitlines() if line.strip().startswith('V'))


def choose_ffmpeg(args, bundled: str) -> tuple[str, str]:
    """Prefer NVENC when requested, or in auto mode at 8K or below."""
    candidates = []
    if args.ffmpeg:
        ffpath = Path(args.ffmpeg).expanduser().resolve()
        if not ffpath.is_file():
            raise FileNotFoundError(f'--ffmpeg not found: {ffpath}')
        candidates = [str(ffpath)]
    else:
        local = shutil.which('ffmpeg')
        candidates = ([local] if local else []) + [bundled]
    if args.codec == 'hevc_nvenc' or (args.codec == 'auto' and args.long_edge <= 8192):
        for binary in dict.fromkeys(candidates):
            if not encoder_available(binary, 'hevc_nvenc'):
                continue
            # A listed encoder can still require a newer NVENC API than the driver.
            cmd = [binary, '-nostdin', '-hide_banner', '-loglevel', 'error',
                   '-f', 'lavfi', '-i', 'color=black:s=320x240:r=24',
                   '-frames:v', '1', '-vf', 'format=yuv420p',
                   *encoder_opts('hevc_nvenc', args.quality, args.encoder_speed, 1),
                   '-f', 'null', '-']
            try:
                result = subprocess.run(cmd, capture_output=True, timeout=15)
                if result.returncode == 0:
                    return binary, 'hevc_nvenc'
                reason = result.stderr.decode(errors='replace').strip().splitlines()
                detail = reason[0] if reason else f'FFmpeg exit {result.returncode}'
            except subprocess.TimeoutExpired:
                detail = 'test timed out after 15 seconds'
            say(f'[WARNING] NVENC test failed ({binary}): {detail}')
        if args.codec == 'hevc_nvenc':
            raise RuntimeError('NVENC unavailable. Use --codec auto or --codec vp9.')
        say('[VIDEO] NVENC unavailable. Trying CPU encoding (VP9).')
    chosen_codec = 'vp9' if args.codec == 'auto' else args.codec
    for binary in candidates:
        if encoder_available(binary, chosen_codec):
            return binary, chosen_codec
    raise RuntimeError(f'FFmpeg encoder {chosen_codec} is not available. '
                       'For hevc_nvenc, install an FFmpeg build with NVENC and a '
                       'compatible NVIDIA GPU, or use --codec vp9.')


def safe_fps(fps: float) -> str:
    for numerator, denominator in ((24000, 1001), (30000, 1001), (60000, 1001),
                                   (120000, 1001)):
        if abs(fps - numerator / denominator) < 0.005:  # Allow two-decimal rounding without matching exact 24 fps.
            return f'{numerator}/{denominator}'
    return f'{fps:.6f}'


def even(value: float) -> int:
    return max(2, int(round(value / 2)) * 2)


def target_dimensions(width: int, height: int, long_edge: int) -> tuple[int, int]:
    factor = long_edge / max(width, height)
    return even(width * factor), even(height * factor)


def gpu_batch(executable: Path, models: Path, source: Path, output: Path,
              model: str, tile: int, gpu_id: int | None, jobs: str) -> None:
    attempts = [(tile, jobs)]
    for reduced in (256, 128, 64, 32):
        if tile == 0 or reduced < tile:
            attempts.append((reduced, '1:1:1'))
    last_error = ''
    for tilesize, threadcount in attempts:
        for old in output.glob('*'):
            if old.is_file():
                old.unlink()
        cmd = [str(executable), '-i', str(source), '-o', str(output),
               '-m', str(models), '-n', model, '-s', '4',
               '-t', str(tilesize), '-j', threadcount, '-f', 'png']
        if gpu_id is not None:
            cmd.extend(['-g', str(gpu_id)])
        result = subprocess.run(cmd, cwd=str(executable.parent),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors='replace')
        wanted = sorted(source.glob('*.png'))
        if result.returncode == 0 and wanted and all(
                (output / p.name).is_file() and (output / p.name).stat().st_size > 0
                for p in wanted):
            return
        last_error = result.stdout[-2400:]
        say(f'[GPU] Retrying with tile size {tilesize} in case of low memory...')
    raise RuntimeError('NCNN Vulkan failed for every tile size.\n' + last_error)


def read_tail(path: Path, maxlen=5000) -> str:
    if not path.exists():
        return ''
    with open(path, 'rb') as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - maxlen))
        return f.read().decode('utf-8', errors='replace')


def human(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return 'unknown'
    n = max(0, round(seconds))
    h, rest = divmod(n, 3600)
    m, s = divmod(rest, 60)
    return f'{h}h {m:02d}min {s:02d}s' if h else f'{m}min {s:02d}s'


def fps_fraction(fps: str) -> float:
    return float(fractions.Fraction(fps))


def load_probe(ffmpeg: str, source: Path, fps_override: str | None):
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(source), pix_fmt='rgb24')
    try:
        info = next(reader)
    finally:
        reader.close()
    # Probe the actual autorotated decoded frame, not the coded dimensions.
    # Phone MOV/MP4 files often store portrait orientation as display metadata.
    probe = subprocess.run(
        [ffmpeg, '-nostdin', '-hide_banner', '-i', str(source),
         '-map', '0:v:0', '-an', '-frames:v', '1', '-vf', 'showinfo',
         '-f', 'null', '-'],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, errors='replace', timeout=60)
    match = re.search(r'\bs:(\d+)x(\d+)\b', probe.stderr)
    if probe.returncode or not match:
        raise RuntimeError('Cannot probe decoded video orientation: ' + probe.stderr[-1000:])
    width, height = map(int, match.groups())
    if width <= 0 or height <= 0:
        raise RuntimeError('Invalid video dimensions.')
    duration = float(info.get('duration') or 0)
    if fps_override:
        fr = fractions.Fraction(fps_override)
        if fr <= 0 or fr > 240:
            raise ValueError('--fps must be between 0 and 240.')
        fps = str(fr)
    else:
        source_fps = float(info.get('fps') or 0)
        if not 0 < source_fps <= 240:
            raise RuntimeError('Unknown frame rate. Pass --fps 25 for example.')
        fps = safe_fps(source_fps)
    return width, height, duration, fps


def start_decoder(ffmpeg: str, source: Path, fps: str, workdir: Path):
    # The fps filter produces constant-frame-rate video BEFORE splitting into chunks.
    # Chunks are then cut by frame count, never by approximate -ss seeks.
    cmd = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-i',
           str(source), '-map', '0:v:0', '-an', '-sn', '-vf', f'fps={fps}',
           '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    logfile = open(workdir / 'decoder.log', 'wb')
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=logfile, bufsize=32 * 1024 * 1024)
        return proc, logfile
    except Exception:
        logfile.close()
        raise


def read_frame(stream, bytecount: int) -> bytes | None:
    # A single read() may return fewer bytes than a full frame, so loop until complete.
    blocks = []
    got = 0
    while got < bytecount:
        block = stream.read(bytecount - got)
        if not block:
            if got:
                raise RuntimeError(f'Incomplete raw frame ({got}/{bytecount} bytes).')
            return None
        blocks.append(block)
        got += len(block)
    return b''.join(blocks)


def encoder_opts(codec: str, quality: int, speed: int, threads: int) -> list[str]:
    if codec == 'vp9':
        return ['-c:v', 'libvpx-vp9', '-deadline', 'good', '-cpu-used', str(speed),
                '-row-mt', '1', '-tile-columns', '3', '-threads', str(threads),
                '-lag-in-frames', '0', '-b:v', '0', '-crf', str(quality)]
    if codec == 'hevc_nvenc':
        return ['-c:v', 'hevc_nvenc', '-preset', 'p4', '-tune', 'hq',
                '-rc', 'vbr', '-cq', str(min(quality, 51)), '-b:v', '0']
    if codec == 'ffv1':
        return ['-c:v', 'ffv1', '-level', '3', '-slices', '16', '-slicecrc', '0',
                '-threads', str(threads)]
    raise RuntimeError(f'Invalid codec: {codec}')


def encode_one(ffmpeg: str, input_dir: Path, destination: Path,
               fps: str, width: int, height: int, codec: str,
               quality: int, speed: int, threads: int, frame_count: int,
               log_file: Path) -> None:
    partial = destination.with_suffix('.part.mkv')
    partial.unlink(missing_ok=True)
    vf = f'scale={width}:{height}:flags=lanczos,setsar=1,'
    vf += 'format=yuv444p' if codec == 'ffv1' else 'format=yuv420p'
    cmd = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'warning', '-y',
           '-framerate', fps, '-start_number', '0', '-i',
           str(input_dir / '%06d.png'), '-frames:v', str(frame_count),
           '-an', '-vf', vf, *encoder_opts(codec, quality, speed, threads),
           '-f', 'matroska', str(partial)]
    try:
        with open(log_file, 'wb') as err:
            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err,
                                    stdin=subprocess.DEVNULL)
        if result.returncode or not partial.is_file() or partial.stat().st_size < 200:
            raise RuntimeError('Chunk encoding failed: ' + read_tail(log_file))
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def write_json_atomic(path: Path, data) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def process_chunk(job):
    """Python thread: drives a GPU engine process and an FFmpeg encoder for one chunk."""
    args = job['args']
    chunkid = job['index']
    folder = job['folder']
    count = job['frames']
    segments = job['segments']
    dest = segments / f'{chunkid:06d}.mkv'
    sidecar = segments / f'{chunkid:06d}.json'
    begun = time.perf_counter()
    upscale_dir = folder / 'upscaled'
    upscale_dir.mkdir(exist_ok=True)
    try:
        if job['use_ai']:
            gpu_batch(job['exe'], job['models'], folder / 'input', upscale_dir,
                      args.model, args.tile, args.gpu, args.jobs)
            frames_dir = upscale_dir
        else:
            frames_dir = folder / 'input'
        encode_one(job['ffmpeg'], frames_dir, dest, job['fps'],
                   job['width'], job['height'], job['codec'],
                   args.quality, args.encoder_speed,
                   job['per_worker_threads'], count,
                   folder / 'encode.log')
        write_json_atomic(sidecar, {'frames': count, 'seconds': time.perf_counter() - begun})
        return {'index': chunkid, 'frames': count, 'seconds': time.perf_counter() - begun}
    finally:
        # An interruption keeps only fully validated segments.
        shutil.rmtree(folder, ignore_errors=True)


def already_done(segments: Path, index: int, frames: int) -> bool:
    video = segments / f'{index:06d}.mkv'
    meta = segments / f'{index:06d}.json'
    if not video.is_file() or video.stat().st_size <= 200 or not meta.is_file():
        return False
    try:
        return int(json.loads(meta.read_text(encoding='utf-8'))['frames']) == frames
    except (ValueError, KeyError, OSError):
        return False


def concat_and_mux(ffmpeg: str, segments: Path, source: Path, final: Path,
                   segment_counts: list[int], fps_value: float) -> None:
    playlist = segments / 'concat.txt'
    fps_exact = fractions.Fraction(str(fps_value)).limit_denominator(1000000)
    # Segment durations are computed from the exact frame count and frame rate.
    lines = ['ffconcat version 1.0']
    for ix, count in enumerate(segment_counts):
        dest = segments / f'{ix:06d}.mkv'
        if not already_done(segments, ix, count):
            raise RuntimeError(f'Missing or incomplete segment: {ix:06d}.mkv')
        lines.extend([f"file '{dest.name}'", f'duration {count / float(fps_exact):.9f}'])
    playlist.write_text('\n'.join(lines) + '\n', encoding='ascii')
    tmpfinal = final.with_name(final.stem + '.assembling.mkv')
    tmpfinal.unlink(missing_ok=True)
    # Video and audio are stream-copied: the video is encoded only once.
    cmd = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'warning', '-y',
           '-f', 'concat', '-safe', '0', '-i', str(playlist), '-i', str(source),
           '-map', '0:v:0', '-map', '1:a?', '-map_metadata', '1',
           '-c:v', 'copy', '-c:a', 'copy', '-t', f'{sum(segment_counts) / fps_value:.6f}',
           '-f', 'matroska', str(tmpfinal)]
    log_file = segments / 'assembly.log'
    with open(log_file, 'wb') as err:
        result = subprocess.run(cmd, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=err)
    if result.returncode or not tmpfinal.is_file() or tmpfinal.stat().st_size < 200:
        raise RuntimeError('Assembly or audio copy failed. ' + read_tail(log_file))
    tmpfinal.replace(final)


def run_smart(args):
    from PIL import Image
    import imageio_ffmpeg

    source = Path(args.video).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f'Video not found: {source}')
    final = (Path(args.output).expanduser().resolve() if args.output
             else source.with_name(f'{source.stem}_{args.long_edge}px_smart.mkv'))
    if final.suffix.lower() != '.mkv':
        raise ValueError('The output must have a .mkv extension.')
    if final == source:
        raise ValueError('The output file cannot replace the source file.')
    final.parent.mkdir(parents=True, exist_ok=True)
    bundled = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg, codec = choose_ffmpeg(args, bundled)
    w, h, duration, fps = load_probe(ffmpeg, source, args.fps)
    fpfloat = fps_fraction(fps)
    target_w, target_h = target_dimensions(w, h, args.long_edge)
    if codec == 'hevc_nvenc' and max(target_w, target_h) > 8192:
        raise RuntimeError('The output exceeds the expected NVENC limit. '
                           'Choose --codec vp9 or a lower resolution.')
    if target_w * target_h > 150_000_000:
        say('[WARNING] Very high resolution: disk, RAM and encoding cost will be large.')
    if max(target_w, target_h) > 8192:
        say('[WARNING] Above 8K: some encoders and players will refuse this video.')
    use_ai = (max(target_w / w, target_h / h) > 1.0) and not args.cpu_only
    if use_ai:
        exe, models = engine_for(args.model, args.engine)
        say(f'[GPU] NCNN Vulkan: {exe}')
    else:
        exe, models = None, None
        say('[CPU] Lanczos resize only, no AI processing.')
    say(f'[VIDEO] {w}x{h} @ {fps} fps | metadata duration: {human(duration)}')
    say(f'[OUTPUT] {target_w}x{target_h} | {codec} | workers={args.workers} '
        f'| {args.chunk_frames} frames/segment')
    say('[METHOD] Constant-frame-rate decoder + exact-frame-count segments. '
        'CPU extraction, GPU upscaling, encoding, video concat, audio copy.')
    workdir = (Path(args.workdir).expanduser().resolve() if args.workdir
               else final.with_name(final.stem + '_work'))
    workdir.mkdir(parents=True, exist_ok=True)
    segments = workdir / 'segments'
    segments.mkdir(parents=True, exist_ok=True)
    chunksroot = workdir / 'chunks'
    chunksroot.mkdir(parents=True, exist_ok=True)
    # Prevents silently reusing segments produced from another source or settings.
    signature = {
        'source': str(source), 'file_bytes': source.stat().st_size,
        'mtime_ns': source.stat().st_mtime_ns, 'fps': fps,
        'source_width': w, 'source_height': h,
        'width': target_w, 'height': target_h, 'codec': codec,
        'quality': args.quality, 'speed': args.encoder_speed,
        'model': args.model, 'tile': args.tile, 'jobs': args.jobs,
        'gpu': args.gpu, 'chunk_frames': args.chunk_frames,
        'cpu_only': args.cpu_only, 'max_frames': args.max_frames,
    }
    manifest = workdir / 'manifest.json'
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding='utf-8'))
        if old != signature:
            raise RuntimeError('This work folder belongs to another configuration. '
                               'Choose another --workdir, or back up and delete '
                               f'{workdir}.')
        say('[RESUME] Looking for segments that are already complete...')
    else:
        if any(segments.glob('*.mkv')):
            raise RuntimeError('Work folder has segments but no manifest; refusing to reuse it.')
        write_json_atomic(manifest, signature)
    per_worker_threads = max(1, args.threads // args.workers)
    total_guess = round(duration * fpfloat) if duration > 0 else None
    if args.max_frames:
        total_guess = min(total_guess, args.max_frames) if total_guess else args.max_frames
    if total_guess:
        say(f'[ESTIMATE] ~{total_guess:,} frames, '
            f'~{math.ceil(total_guess / args.chunk_frames):,} segments. '
            'The ETA becomes accurate after the first real segment.')
    started = time.perf_counter()
    fresh_frames = 0
    finished_frames = 0
    frames_seen = 0
    counts: list[int] = []
    segment_seconds = []
    decoder, decoder_log = start_decoder(ffmpeg, source, fps, workdir)
    reached_eof = False
    frame_bytes = w * h * 3
    if frame_bytes > 600_000_000:
        decoder.kill()
        decoder.wait(timeout=15)
        decoder_log.close()
        raise RuntimeError('Frame too large for in-memory raw RGB decoding.')

    def record_result(future):
        nonlocal finished_frames, fresh_frames
        item = future.result()
        finished_frames += item['frames']
        fresh_frames += item['frames']
        segment_seconds.append(item['seconds'])
        elapsed = time.perf_counter() - started
        # Real throughput of this run, including startup and decoding.
        rate = max(0.001, fresh_frames / max(elapsed, 0.001))
        remaining = max(0, total_guess - finished_frames) if total_guess else None
        eta = (remaining / rate) if remaining is not None else None
        percentage = min(99.9, finished_frames / total_guess * 100) if total_guess else None
        pct = f'{percentage:.1f}%' if percentage is not None else '??%'
        say(f'[PROGRESS] {pct} | {finished_frames} frames done '
            f'| {rate:.2f} fps | ETA ~{human(eta)} '
            f'| elapsed {human(elapsed)}')

    def flush_one(pending: dict):
        # At most 1 + workers segments in flight, which bounds temporary disk usage.
        first = next(iter(pending))
        future = pending.pop(first)
        record_result(future)

    try:
        # Workers run external NCNN/FFmpeg processes, so the GIL is not a bottleneck.
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending = {}
            chunkid = 0
            while True:
                while len(pending) >= args.workers + 1:
                    flush_one(pending)
                folder = chunksroot / f'{chunkid:06d}'
                input_dir = folder / 'input'
                if input_dir.exists():
                    shutil.rmtree(folder)
                input_dir.mkdir(parents=True, exist_ok=True)
                count = 0
                skip_existing = False
                while count < args.chunk_frames:
                    if args.max_frames is not None and frames_seen >= args.max_frames:
                        break
                    data = read_frame(decoder.stdout, frame_bytes)
                    if data is None:
                        reached_eof = True
                        break
                    # No frame is ever dropped between segments.
                    if not skip_existing and count == 0 and already_done(segments, chunkid, args.chunk_frames):
                        skip_existing = True
                    if not skip_existing:
                        # PNG compress_level=1 is fast and lossless.
                        Image.frombytes('RGB', (w, h), data).save(
                            input_dir / f'{count:06d}.png', 'PNG', compress_level=1)
                    count += 1
                    frames_seen += 1
                if count == 0:
                    shutil.rmtree(folder, ignore_errors=True)
                    break
                counts.append(count)
                # The last segment may be shorter than the others.
                if already_done(segments, chunkid, count):
                    say(f'[RESUME] Segment {chunkid:06d} already computed ({count} frames)')
                    shutil.rmtree(folder, ignore_errors=True)
                    finished_frames += count
                elif skip_existing:
                    raise RuntimeError('Cache inconsistency: segment looks complete '
                                       'but the frame count differs.')
                else:
                    job = {'args': args, 'index': chunkid, 'folder': folder,
                           'frames': count, 'segments': segments, 'ffmpeg': ffmpeg,
                           'fps': fps, 'width': target_w, 'height': target_h,
                           'codec': codec, 'use_ai': use_ai, 'exe': exe,
                           'models': models, 'per_worker_threads': per_worker_threads}
                    pending[chunkid] = executor.submit(process_chunk, job)
                chunkid += 1
                if count < args.chunk_frames:
                    break
            while pending:
                flush_one(pending)
        if reached_eof:
            decode_exit = decoder.wait(timeout=60)
            if decode_exit:
                raise RuntimeError('FFmpeg decoding was interrupted: '
                                   + read_tail(workdir / 'decoder.log'))
    finally:
        if decoder.stdout:
            decoder.stdout.close()
        if decoder.poll() is None:
            decoder.kill()
        decoder.wait(timeout=30)
        decoder_log.close()
    if not counts:
        raise RuntimeError('No frame was decoded. ' + read_tail(workdir / 'decoder.log'))
    say(f'[ASSEMBLY] {len(counts)} segments / {frames_seen} frames. '
        'Lossless concat + original audio...')
    concat_and_mux(ffmpeg, segments, source, final, counts, fpfloat)
    say(f'[DONE] {final} | total time {human(time.perf_counter() - started)} '
        f'| {frames_seen} frames | source untouched')
    if not args.keep_work:
        shutil.rmtree(workdir, ignore_errors=True)
    else:
        say(f'[CACHE] Kept in {workdir}')


def main():
    parser = argparse.ArgumentParser(
        description='Upscale videos to 16K with Real-ESRGAN on any Vulkan GPU: '
                    'real ETA, resumable chunks, parallel workers and audio copy.')
    parser.add_argument('video', help='Source video: MP4, MKV, MOV...')
    parser.add_argument('--output', help='Final MKV file')
    parser.add_argument('--long-edge', type=int, default=15360,
                        help='Long edge in pixels (15360 = 16K, 7680 = 8K, 3840 = 4K)')
    parser.add_argument('--chunk-frames', type=int, default=12,
                        help='Frames per segment (default 12; increase with fast SSD and enough RAM)')
    parser.add_argument('--workers', type=int, default=1,
                        help='Parallel GPU/encoder workers (1 is safe; try 2)')
    parser.add_argument('--fps', help='Force the frame rate, e.g. 25 or 30000/1001')
    parser.add_argument('--max-frames', type=int, help='Test on N frames; audio is truncated')
    parser.add_argument('--workdir', help='Work folder for resume and cache')
    parser.add_argument('--keep-work', action='store_true', help='Keep reusable segments')
    parser.add_argument('--model', choices=MODELS, default='realesrgan-x4plus')
    parser.add_argument('--tile', type=int, default=0)
    parser.add_argument('--jobs', default='2:2:2', help='NCNN threads load:proc:save')
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--engine', help='Path to an installed official NCNN engine')
    parser.add_argument('--codec', choices=['auto', 'vp9', 'hevc_nvenc', 'ffv1'], default='auto')
    parser.add_argument('--ffmpeg', help='Path to an FFmpeg executable (for example with NVENC)')
    parser.add_argument('--quality', type=int, default=27)
    parser.add_argument('--encoder-speed', type=int, default=5)
    parser.add_argument('--threads', type=int, default=min(os.cpu_count() or 8, 16))
    parser.add_argument('--cpu-only', action='store_true', help='No AI: plain Lanczos on CPU')
    args = parser.parse_args()
    if not 128 <= args.long_edge <= 16384:
        parser.error('--long-edge must be between 128 and 16384.')
    if not 1 <= args.chunk_frames <= 240:
        parser.error('--chunk-frames must be between 1 and 240.')
    if not 1 <= args.workers <= 4:
        parser.error('--workers must be between 1 and 4.')
    if args.tile not in (0,) and args.tile < 32:
        parser.error('--tile must be 0 or at least 32.')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive.')
    if not 0 <= args.quality <= 63:
        parser.error('--quality must be between 0 and 63.')
    if args.encoder_speed not in range(0, 6):
        parser.error('--encoder-speed must be between 0 and 5.')
    if args.threads < 1:
        parser.error('--threads must be positive.')
    if not bootstrap(sys.argv[1:]):
        return
    run_smart(args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n[STOPPED] Completed segments are kept and can be resumed.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'\n[ERROR] {exc}', file=sys.stderr)
        sys.exit(1)

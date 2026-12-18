"""Find a compatible FFmpeg pair or install the Windows build locally."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
import zipfile

BIN = Path(__file__).resolve().parent / '.yelda-ffmpeg'
URL = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'


def check(binary):
    probe = binary.with_name('ffprobe' + binary.suffix)
    if not probe.is_file():
        raise RuntimeError(f'Missing {probe}')
    subprocess.run([str(probe), '-version'], check=True, stdout=subprocess.DEVNULL)
    for option, name in [('-encoders', 'hevc_nvenc'), ('-decoders', 'h264_cuvid')]:
        listing = subprocess.check_output([str(binary), '-hide_banner', option])
        if name.encode() not in listing.split():
            raise RuntimeError(f'{binary} lacks {name}')
    return str(binary)


def find_ffmpeg(custom=None):
    if custom:
        return check(Path(shutil.which(custom) or custom).resolve())
    for binary in (BIN / 'ffmpeg.exe', shutil.which('ffmpeg')):
        if binary and Path(binary).is_file():
            try:
                return check(Path(binary).absolute())
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                print(error, flush=True)
    raise RuntimeError('FFmpeg/ffprobe NVENC + CUVID missing. Run installation.bat.')


def install():
    print('Downloading FFmpeg and ffprobe from gyan.dev...', flush=True)
    BIN.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BIN) as folder:
        root = Path(folder)
        archive = root / 'ffmpeg.zip'
        with urlopen(URL + '.sha256', timeout=60) as response:
            expected = response.read().decode().split()[0].lower()
        digest = hashlib.sha256()
        with urlopen(URL, timeout=120) as response, archive.open('wb') as output:
            while block := response.read(1024 * 1024):
                digest.update(block)
                output.write(block)
        if digest.hexdigest() != expected:
            raise RuntimeError('FFmpeg SHA256 mismatch. Download rejected.')
        with zipfile.ZipFile(archive) as package:
            for name in ('ffmpeg.exe', 'ffprobe.exe'):
                member, = [m for m in package.namelist() if m.endswith('/bin/' + name)]
                with package.open(member) as src, (root / name).open('wb') as dest:
                    shutil.copyfileobj(src, dest)
        check(root / 'ffmpeg.exe')
        for name in ('ffmpeg.exe', 'ffprobe.exe'):
            (root / name).replace(BIN / name)


if __name__ == '__main__':
    try:
        print(find_ffmpeg())
    except RuntimeError:
        install()
        print(find_ffmpeg())

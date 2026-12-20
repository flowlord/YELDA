#!/usr/bin/env python3
"""CUDA Real-ESRGAN with NVDEC and NVENC."""
from __future__ import annotations

import argparse
import concurrent.futures
import fractions
import hashlib
import json
import math
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
from video_tools import find_ffmpeg
from gpu import MODELS, Upscaler


def say(message: str) -> None:
    print(message, flush=True)


def decoder_options(ffmpeg, source):
    probe = Path(ffmpeg).with_name('ffprobe' + Path(ffmpeg).suffix)
    codec = subprocess.check_output(
        [str(probe), '-v', 'error', '-select_streams', 'v:0', '-show_entries',
         'stream=codec_name', '-of', 'csv=p=0', str(source)], text=True).strip()
    if codec not in {'h264', 'hevc', 'av1', 'vp9', 'vp8', 'mpeg2video', 'mpeg4', 'mjpeg', 'vc1'}:
        raise RuntimeError(f'No supported NVIDIA decoder for {codec}')
    # CUVID always uses NVDEC and returns host frames for the RGB pipe.
    return ['-c:v', codec + '_cuvid', '-gpu', '0']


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
    options = decoder_options(ffmpeg, source)
    # Probe the actual autorotated decoded frame, not the coded dimensions.
    # Phone MOV/MP4 files often store portrait orientation as display metadata.
    probe = subprocess.run(
        [ffmpeg, '-nostdin', '-hide_banner', *options, '-i', str(source),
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
    stamp = re.search(r'Duration: (\d+):(\d+):([\d.]+)', probe.stderr)
    duration = sum(float(n)*unit for n, unit in zip(stamp.groups(), (3600, 60, 1))) if stamp else 0
    if fps_override:
        fr = fractions.Fraction(fps_override)
        if fr <= 0 or fr > 240:
            raise ValueError('--fps must be between 0 and 240.')
        fps = str(fr)
    else:
        match = re.search(r'Video:.*?([\d.]+) fps', probe.stderr)
        source_fps = float(match[1]) if match else 0
        if not 0 < source_fps <= 240:
            raise RuntimeError('Unknown frame rate. Pass --fps 25 for example.')
        fps = safe_fps(source_fps)
    return width, height, duration, fps


def start_decoder(ffmpeg: str, source: Path, fps: str, workdir: Path):
    # The fps filter produces constant-frame-rate video BEFORE splitting into chunks.
    # Chunks are then cut by frame count, never by approximate -ss seeks.
    cmd = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-xerror',
           *decoder_options(ffmpeg, source), '-i',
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


def tile_options(width, height):
    if max(width, height) <= 8192:
        return []
    # Even seams keep all four HEVC frames aligned for 4:2:0.
    x, y = width // 4 * 2, height // 4 * 2
    graph = ['[0:v]split=4[a][b][c][d]']
    opts = []
    for i, label in enumerate(('Top left', 'Top right', 'Bottom left', 'Bottom right')):
        left, top = (x if i % 2 else 0), (y if i >= 2 else 0)
        w, h = (width - x if left else x), (height - y if top else y)
        if min(w, h) < 160:
            raise ValueError('16K aspect ratio too extreme for four NVENC tracks.')
        graph.append(f'[{"abcd"[i]}]crop={w}:{h}:{left}:{top}[q{i}]')
        opts.extend(['-map', f'[q{i}]', f'-metadata:s:v:{i}', f'title={label}'])
    return ['-filter_complex', ';'.join(graph), *opts]


def encode_one(job, destination):
    args = job['args']
    partial = destination.with_suffix('.part.mkv')
    log = job['folder'] / 'encode.log'
    width, height = job['target']
    preset = f'p{7 - args.encoder_speed}'
    cmd = [job['ffmpeg'], '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
           '-f', 'rawvideo', '-pix_fmt', 'rgb0', '-video_size', f'{width}x{height}',
           '-framerate', job['fps'], '-i', 'pipe:0', '-an', *tile_options(width, height),
           '-c:v', 'hevc_nvenc',
           '-gpu', '0', '-preset', preset, '-tune', 'hq', '-rc', 'vbr',
           '-cq', str(args.quality), '-b:v', '0', '-f', 'matroska', str(partial)]
    try:
        with log.open('wb') as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err) as proc:
            try:
                with proc.stdin:
                    for data in job['data']:
                        proc.stdin.write(job['gpu'].render(data, job['size'], job['target'], video=True))
            except BrokenPipeError:
                raise RuntimeError('NVENC failed: ' + read_tail(log)) from None
            if proc.wait() or partial.stat().st_size < 200:
                raise RuntimeError('NVENC failed: ' + read_tail(log))
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def write_json_atomic(path: Path, data) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def process_chunk(job):
    chunkid = job['index']
    folder = job['folder']
    count = job['frames']
    segments = job['segments']
    dest = segments / f'{chunkid:06d}.mkv'
    sidecar = segments / f'{chunkid:06d}.json'
    begun = time.perf_counter()
    try:
        encode_one(job, dest)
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
           '-map', '0:v', '-map', '1:a?', '-map_metadata', '1',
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
    gpu = Upscaler(args.model, args.tile, args.weights)
    ffmpeg = find_ffmpeg(args.ffmpeg)
    codec = 'hevc_nvenc'
    w, h, duration, fps = load_probe(ffmpeg, source, args.fps)
    fpfloat = fps_fraction(fps)
    target_w, target_h = target_dimensions(w, h, args.long_edge)
    if tile_options(target_w, target_h):
        say('[WARNING] Experimental 16K MKV with four quadrant tracks. Requires 2x2 composition.')
    say(f'[VIDEO] {w}x{h} @ {fps} fps | metadata duration: {human(duration)}')
    say(f'[OUTPUT] {target_w}x{target_h} | {codec} | workers=1 '
        f'| {args.chunk_frames} frames/segment')
    say('[METHOD] NVDEC / CUDA FP16 / HEVC NVENC')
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
        'model': args.model, 'tile': args.tile, 'pipeline': 'cuda-v1',
        'weights': hashlib.sha256(Path(args.weights).read_bytes()).hexdigest() if args.weights else None,
        'chunk_frames': args.chunk_frames, 'max_frames': args.max_frames,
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
        # Keep at most two raw segments in memory.
        first = next(iter(pending))
        future = pending.pop(first)
        record_result(future)

    try:
        # Overlap decoding with a single resident CUDA model.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pending = {}
            chunkid = 0
            while True:
                while len(pending) >= 2:
                    flush_one(pending)
                folder = chunksroot / f'{chunkid:06d}'
                folder.mkdir(parents=True, exist_ok=True)
                frames = []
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
                        frames.append(data)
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
                           'fps': fps, 'target': (target_w, target_h), 'size': (w, h),
                           'data': frames, 'gpu': gpu}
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
        description=__doc__)
    parser.add_argument('video', help='Source video: MP4, MKV, MOV...')
    parser.add_argument('--output', help='Final MKV file')
    parser.add_argument('--long-edge', type=int, default=7680)
    parser.add_argument('--chunk-frames', type=int, default=12,
                        help='Frames per segment (default 12; increase with fast SSD and enough RAM)')
    parser.add_argument('--fps', help='Force the frame rate, e.g. 25 or 30000/1001')
    parser.add_argument('--max-frames', type=int, help='Test on N frames; audio is truncated')
    parser.add_argument('--workdir', help='Work folder for resume and cache')
    parser.add_argument('--keep-work', action='store_true', help='Keep reusable segments')
    parser.add_argument('--model', choices=MODELS, default='realesrgan-x4plus')
    parser.add_argument('--tile', type=int, default=0)
    parser.add_argument('--weights', help='Local x4 Real-ESRGAN .pth')
    parser.add_argument('--ffmpeg', help='Path to an FFmpeg executable (for example with NVENC)')
    parser.add_argument('--quality', type=int, default=27)
    parser.add_argument('--encoder-speed', type=int, default=5)
    args = parser.parse_args()
    if not 128 <= args.long_edge <= 15360:
        parser.error('--long-edge must be between 128 and 15360.')
    if not 1 <= args.chunk_frames <= 240:
        parser.error('--chunk-frames must be between 1 and 240.')
    if args.tile not in (0,) and args.tile < 32:
        parser.error('--tile must be 0 or at least 32.')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive.')
    if not 0 <= args.quality <= 51:
        parser.error('--quality must be between 0 and 51.')
    if args.encoder_speed not in range(0, 6):
        parser.error('--encoder-speed must be between 0 and 5.')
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

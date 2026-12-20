<p align="center">
  <img src="logo.png" width="220" alt="YELDA logo: a wine glass above the YELDA wordmark">
</p>

<h1 align="center">YELDA: AI Image & Video Upscaler up to 16K</h1>

<p align="center">
  <strong>Upscale photos and videos to 4K, 8K, or even 16K with Real-ESRGAN on any Vulkan GPU.</strong><br>
  NVIDIA, AMD, and Intel. No PyTorch. No CUDA. Resumable, with ETA and original audio kept.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-orange.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue.svg">
  <img alt="Vulkan GPU" src="https://img.shields.io/badge/GPU-Vulkan-red.svg">
  <img alt="Powered by Real-ESRGAN" src="https://img.shields.io/badge/powered%20by-Real--ESRGAN-success.svg">
</p>

---

## Why YELDA?

Most AI upscalers need a CUDA-only stack, a multi-gigabyte PyTorch install, or a paid cloud account. YELDA is a small, transparent toolkit built around the official **Real-ESRGAN NCNN/Vulkan** engine:

- **Works on almost any GPU.** Vulkan runs on NVIDIA, AMD, and Intel hardware, on Windows and Linux.
- **Lightweight.** The Python environment only needs Pillow and imageio-ffmpeg. No PyTorch, no CUDA toolkit.
- **Built for long videos.** Frame-exact chunks, a live ETA based on real throughput, and resume after an interruption.
- **Keeps your sound.** The source audio is copied losslessly into the output MKV.
- **Honest about extremes.** 16K is a stress test for codecs and players. The tool tells you when an output is risky, and offers a fast 4K test mode.

## Features

| | Image upscaler (`upscale_image_16k.py`) | Video upscaler (`upscale_video_16k.py`) |
|---|---|---|
| AI super-resolution (Real-ESRGAN x4) | Yes | Yes, one neural pass per frame |
| Targets: 720p, 1080p, 4K, 8K, 16K, or any long edge | Yes | Yes |
| Multiple models (photos, anime, animation) | Yes | Yes |
| Two-pass upscale for extra detail | Yes (`--passes 2`) | Not needed for video |
| CPU-only Lanczos fallback | Yes (`--cpu-fallback`) | Yes (`--cpu-only`) |
| Live ETA and progress | n/a | Yes |
| Resume after interruption | n/a | Yes, completed segments are reused |
| Parallel GPU workers | n/a | Yes (`--workers`) |
| Audio kept, no re-encode | n/a | Yes |
| Constant frame rate output | n/a | Yes (VFR converted to CFR) |
| Encoders | n/a | VP9, HEVC via NVENC, or lossless FFV1 |

## Desktop application

Run `python yelda_gui.py` (Windows: `py -3.11 yelda_gui.py`). Tkinter is included with standard Windows Python; Linux may require python3-tk.

Choose Image or Video, browse for a local file, select 720p / 1080p (default) / 4K / 8K / 16K and a processing preset, then click Start upscale. No cloud upload is performed. Output is saved beside the source as PNG or MKV without overwriting existing files.

Portrait 9:16 targets are 2160x3840, 4320x7680 and 8640x15360. Other aspect ratios are preserved. Video probing follows FFmpeg's decoded rotation metadata.

Fast uses one AI pass for images and faster/lower-quality VP9 encoding for videos. Balanced is the default. Quality uses up to two AI passes for images and higher-quality VP9 encoding for videos. Automatic hardware encoding may use different speed settings. CPU mode uses Lanczos without AI. 16K video uses VP9 with smaller chunks; codec and hardware limitations still apply.

## Quick start

### Windows (recommended)

1. Install [Python 3.11](https://www.python.org/downloads/) and a Vulkan-capable GPU driver.
2. Clone the repository:

   ```bash
   git clone https://github.com/flowlord/YELDA.git
   cd YELDA
   ```

3. Upscale an image:

   ```bash
   py -3.11 upscale_image_16k.py photo.jpg
   ```

4. Upscale a video (start small to test):

   ```bash
   py -3.11 upscale_video_16k.py input.mp4 --long-edge 3840 --max-frames 30
   ```

On the first run, YELDA creates a private virtual environment (`.yelda-venv`) and downloads the official Real-ESRGAN NCNN/Vulkan engine into `.realesrgan-ncnn`. Both are ignored by Git.

### Linux and macOS

The automatic engine download targets Windows. On other systems, install the [Real-ESRGAN NCNN/Vulkan engine](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) yourself and point YELDA to it:

```bash
python3.11 upscale_video_16k.py input.mp4 --engine /path/to/realesrgan-ncnn-vulkan
```

## Usage examples

```bash
# 8K still image, anime style
python upscale_image_16k.py drawing.png --long-edge 7680 --model realesrgan-x4plus-anime

# Two AI passes for more detail on a large upscale
python upscale_image_16k.py landscape.jpg --passes 2

# 8K video with 2 GPU workers and a 12-frame segment size
python upscale_video_16k.py holiday.mp4 --long-edge 7680 --workers 2 --chunk-frames 12

# Animation-optimised model, lossless FFV1 output for archiving
python upscale_video_16k.py cartoon.mkv --model realesr-animevideov3 --codec ffv1

# Resume a long job: run the same command again, completed segments are reused
python upscale_video_16k.py movie.mp4 --workdir D:/yelda_work --keep-work
```

## Options at a glance

| Option | Default | What it does |
|---|---|---|
| `--long-edge` | `15360` | Long edge in pixels. `1280` = 720p, `1920` = 1080p, `15360` = 16K, `7680` = 8K, `3840` = 4K |
| `--model` | `realesrgan-x4plus` | `realesr-animevideov3` for video, `realesrgan-x4plus-anime` for drawings |
| `--workers` | `1` | Parallel GPU/encoder workers in the video upscaler (1 to 4) |
| `--chunk-frames` | `12` | Frames per segment. Larger is faster with enough RAM and disk |
| `--max-frames` | none | Process only N frames, for quick tests |
| `--codec` | `auto` | `auto`, `vp9`, `hevc_nvenc` (NVIDIA, up to 8K), or `ffv1` (lossless) |
| `--quality` | `27` | VP9 CRF, from 0 (best) to 63 |
| `--cpu-only` | off | Lanczos resize only, no AI |
| `--engine` | auto | Path to an existing Real-ESRGAN NCNN/Vulkan engine |

Run `python upscale_video_16k.py --help` or `python upscale_image_16k.py --help` for the full list.

## How it works

```
source video ──► constant-frame-rate decoder (FFmpeg)
                    │  exact-frame-count segments
                    ▼
        PNG frames ──► Real-ESRGAN x4 on the GPU (NCNN/Vulkan)
                    ▼
        Lanczos resize to the exact target (FFmpeg)
                    ▼
        segment encoding (VP9 / HEVC NVENC / FFV1) ──► lossless concat
                    ▼
        final .mkv with the original audio
```

## Requirements

- Python 3.11 or newer
- A GPU with a Vulkan 1.x driver (for AI modes). `--cpu-only` works without one.
- Enough disk space for temporary frames. Plan for several gigabytes per minute at 8K and above.
- For 16K, a machine with plenty of RAM and disk. 16K output is extreme and not every player supports it.

## Credits and licenses

YELDA's scripts are released under the [MIT License](LICENSE).

YELDA is a wrapper around **Real-ESRGAN** by Xintao Wang, Liangbin Xie, Chao Dong, and Ying Shan (Tencent ARC Lab and contributors), licensed under BSD-3-Clause. The NCNN/Vulkan build is downloaded from the official Real-ESRGAN releases and is not redistributed here. Please read and respect the upstream licenses:

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan)
- [FFmpeg](https://ffmpeg.org/) (bundled via imageio-ffmpeg)

If YELDA helps your work, a star on this repository helps other people find it.

## Keywords

AI upscaler · image upscaler · video upscaler · super-resolution · Real-ESRGAN · 16K upscaling · 8K upscaling · 4K upscaler · NCNN Vulkan · FFmpeg · open source · Python

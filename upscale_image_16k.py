"""CUDA still image upscaling."""
import argparse
from pathlib import Path
from gpu import MODELS, Upscaler


def process(args):
    from PIL import Image, ImageOps
    source = Path(args.image).expanduser().resolve()
    target = (Path(args.output).expanduser().resolve() if args.output
              else source.with_name(source.stem + '_16k.png'))
    if target == source:
        raise ValueError('The output file must differ from the source file.')
    gpu = Upscaler(args.model, args.tile, args.weights)
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original)
        alpha = 'A' in image.getbands() or 'transparency' in image.info
        mode = 'RGBA' if alpha else 'RGB'
        ratio = args.long_edge / max(image.size)
        size = tuple(max(1, round(n * ratio)) for n in image.size)
        print(f'[CUDA] {image.size} -> {size}', flush=True)
        data = gpu.render(image.convert(mode).tobytes(), image.size, size, args.passes, alpha=alpha)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes(mode, size, data).save(target, format='PNG', compress_level=1)
    print(f'[DONE] {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('--output')
    parser.add_argument('--long-edge', type=int, default=15360)
    parser.add_argument('--model', choices=MODELS, default='realesrgan-x4plus')
    parser.add_argument('--weights', help='Local x4 Real-ESRGAN .pth')
    parser.add_argument('--passes', type=int, choices=(1, 2), default=1)
    parser.add_argument('--tile', type=int, default=0)
    args = parser.parse_args()
    if not 128 <= args.long_edge <= 32768 or (args.tile and args.tile < 32):
        parser.error('Expected edge 128–32768 and tile 0 or >=32.')
    process(args)


if __name__ == '__main__':
    main()

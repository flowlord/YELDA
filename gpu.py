"""One resident Real-ESRGAN model per process, on CUDA device zero."""
from pathlib import Path

MODELS = {
    'realesrgan-x4plus': 'v0.1.0/RealESRGAN_x4plus.pth',
    'realesrgan-x4plus-anime': 'v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth',
    'realesrnet-x4plus': 'v0.1.1/RealESRNet_x4plus.pth',
    'realesr-animevideov3': 'v0.2.5.0/realesr-animevideov3.pth',
}


def require_cuda(torch):
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError('NVIDIA CUDA required. Check driver and CUDA PyTorch installation.')
    print('[CUDA] ' + torch.cuda.get_device_name(0), flush=True)


class Upscaler:
    def __init__(self, model, tile, weights=None):
        import torch
        require_cuda(torch)
        self.torch = torch
        self.tile = tile
        self.model = None
        self.name = model
        self.weights = weights

    def load(self):
        from spandrel import ModelLoader

        torch = self.torch
        if self.weights:
            state = torch.load(Path(self.weights), map_location='cpu', weights_only=True)
        else:
            url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/' + MODELS[self.name]
            state = torch.hub.load_state_dict_from_url(url, map_location='cpu', weights_only=True)
        desc = ModelLoader(device='cuda:0').load_from_state_dict(state.get('params_ema', state.get('params', state)))
        if desc.scale != 4 or desc.input_channels != 3 or desc.output_channels != 3:
            raise ValueError('Expected an RGB x4 Real-ESRGAN model.')
        self.model = desc.model.eval().to(device='cuda:0', dtype=torch.float16,
                                          memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True

    def upscale(self, x):
        torch = self.torch
        if self.model is None:
            self.load()
        _, channels, h, w = x.shape
        out = x.new_empty((1, channels, h * 4, w * 4))
        # Reserve space for cuDNN workspaces and the decoder/encoder.
        free, _ = torch.cuda.mem_get_info(0)
        tile = self.tile or (768 if free > 14 * 2**30 else 512)
        while True:
            try:
                self.tiles(x, out, tile)
                self.tile = tile
                return out
            except torch.cuda.OutOfMemoryError:
                if tile <= 64:
                    raise
                tile = max(64, tile // 2)
                print(f'[CUDA] Retrying with {tile}px tiles', flush=True)
            torch.cuda.empty_cache()

    def tiles(self, x, out, tile):
        h, w = x.shape[-2:]
        for y in range(0, h, tile):
            for left in range(0, w, tile):
                top, start = max(0, y - 32), max(0, left - 32)
                patch = x[:, :, top:y+tile+32, start:left+tile+32]
                result = self.model(patch.contiguous(memory_format=self.torch.channels_last))
                view = out[:, :, 4*y:4*(y+tile), 4*left:4*(left+tile)]
                dy, dx = 4*(y-top), 4*(left-start)
                view.copy_(result[:, :, dy:dy+view.size(2), dx:dx+view.size(3)])
                del result

    def render(self, data, size, target, passes=1, video=False, alpha=False):
        torch = self.torch
        w, h = size
        with torch.inference_mode():
            pixels = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(h, w, -1)
            x = pixels.to('cuda:0', dtype=torch.float16).permute(2, 0, 1)[None].div_(255)
            rgb = x[:, :3]
            for _ in range(passes):
                if max(rgb.shape[-2:]) >= max(target):
                    break
                rgb = self.upscale(rgb).clamp_(0, 1)

            def resize(t):
                if t.shape[-2:] == target[::-1]:
                    return t
                return torch.nn.functional.interpolate(t, size=target[::-1],
                                                       mode='bicubic', align_corners=False)

            rgb = resize(rgb)
            if alpha:
                rgb = torch.cat((rgb, resize(x[:, 3:])), dim=1)
            elif video:
                rgb = torch.nn.functional.pad(rgb, (0, 0, 0, 0, 0, 1), value=1)
            output = rgb[0].permute(1, 2, 0).mul_(255).round_().clamp_(0, 255).byte()
            return output.contiguous().cpu().numpy().tobytes()

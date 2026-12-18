import importlib.util
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gpu import Upscaler, require_cuda
from upscale_video_16k import decoder_options, target_dimensions, tile_options
from yelda_gui import build_command


class GPUOnly(unittest.TestCase):
    def test_load_downloaded_model(self):
        torch = Mock()
        torch.cuda.get_device_name.return_value = 'Mock GPU'
        torch.hub.load_state_dict_from_url.return_value = {'params_ema': {'weight': 1}}
        loader = Mock()
        load = loader.return_value.load_from_state_dict
        load.return_value = SimpleNamespace(scale=4, input_channels=3, output_channels=3, model=Mock())
        with patch.dict('sys.modules', {'torch': torch, 'spandrel': SimpleNamespace(ModelLoader=loader)}):
            gpu = Upscaler('realesrgan-x4plus', 0)
            gpu.load()
        loader.assert_called_once_with(device='cuda:0')
        load.assert_called_once_with({'weight': 1})
        self.assertIs(gpu.model, load.return_value.model.eval.return_value.to.return_value)

    def test_no_cuda(self):
        with self.assertRaisesRegex(RuntimeError, 'CUDA required'):
            require_cuda(SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))

    def test_video_limit(self):
        cmd = build_command('Video', 'in', 'out', '16K', 'Quality')
        self.assertIn('15360', cmd)
        self.assertEqual(tile_options(7680, 4320), [])
        self.assertEqual(tile_options(15360, 8640).count('-map'), 4)
        self.assertIn('crop=4322:7680:4320:7680', tile_options(8642, 15360)[1])
        self.assertEqual(target_dimensions(1080, 1920, 7680), (4320, 7680))

    def test_cli_guards(self):
        for kind, resolution in [('Video', '8K'), ('Image', '16K')]:
            for mode in ('Fast', 'Balanced', 'Quality'):
                cmd = build_command(kind, 'in', 'out', resolution, mode)
                for flag in ('--cpu-only', '--cpu-fallback', '--codec=vp9'):
                    result = subprocess.run(cmd + [flag], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn('unrecognized arguments', result.stderr)

    @patch('upscale_video_16k.subprocess.check_output')
    def test_decoder(self, probe):
        probe.return_value = 'h264'
        self.assertIn('h264_cuvid', decoder_options('ffmpeg', 'input'))
        probe.return_value = 'prores'
        with self.assertRaises(RuntimeError):
            decoder_options('ffmpeg', 'input')

    def test_nvenc_only(self):
        code = Path(__file__).with_name('upscale_video_16k.py').read_text()
        self.assertIn("'-c:v', 'hevc_nvenc'", code)
        self.assertNotIn('libvpx', code)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
    def test_cuda_tiles(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('No CUDA device')
        gpu = Upscaler('realesrgan-x4plus', 64)
        gpu.model = torch.nn.Upsample(scale_factor=4, mode='nearest').cuda()
        data = bytes([12, 45, 99]) * (97 * 80)
        result = gpu.render(data, (97, 80), (384, 320), video=True)
        self.assertEqual(result, bytes([12, 45, 99, 255]) * (384 * 320))

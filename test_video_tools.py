import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import video_tools


class Installer(unittest.TestCase):
    @patch('video_tools.urlopen')
    @patch('video_tools.check')
    def test_verified_install(self, check, fetch):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as package:
            package.writestr('build/bin/ffmpeg.exe', b'encoder')
            package.writestr('build/bin/ffprobe.exe', b'probe')
        data = archive.getvalue()
        with tempfile.TemporaryDirectory() as temp, patch.object(video_tools, 'BIN', Path(temp)):
            fetch.side_effect = [io.BytesIO(b'bad'), io.BytesIO(data)]
            with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                video_tools.install()
            check.assert_not_called()
            self.assertEqual(list(Path(temp).iterdir()), [])
            fetch.side_effect = [io.BytesIO(hashlib.sha256(data).hexdigest().encode()), io.BytesIO(data)]
            video_tools.install()
            check.assert_called_once()
            self.assertEqual((Path(temp) / 'ffmpeg.exe').read_bytes(), b'encoder')
            self.assertEqual((Path(temp) / 'ffprobe.exe').read_bytes(), b'probe')

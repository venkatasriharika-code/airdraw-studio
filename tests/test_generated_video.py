"""Offline tests of the Replicate contract. No paid predictions are created."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(os.environ.get('AIRDRAW_ROOT', Path(__file__).resolve().parents[1]))))
import numpy as np
import cv2
from airdraw.generation.generated_video import generate_motion, image_data_uri, decode_video, MODEL_URL


def response(payload, ok=True, status=200):
    result = Mock()
    result.ok = ok
    result.status_code = status
    result.json.return_value = payload
    return result


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((256, 256, 3), 200, dtype=np.uint8)

    def test_missing_token_never_calls_provider(self):
        http = Mock()
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'REPLICATE_API_TOKEN'):
                generate_motion(self.image, 'A flower opens', session=http)
        http.post.assert_not_called()

    def test_prediction_and_download(self):
        http = Mock()
        http.post.return_value = response({'id': 'abc123', 'status': 'starting'})
        http.get.return_value = response({'status': 'succeeded', 'output': 'https://example.org/video.mp4'})
        download = Mock(content=b'original mp4')
        frames = [self.image, self.image]
        with patch('airdraw.generation.replicate_api.time.sleep'), patch('airdraw.generation.replicate_api.requests.get', return_value=download) as fetch, \
             patch('airdraw.generation.generated_video.decode_video', return_value=(frames, 16)):
            data, preview, fps = generate_motion(self.image, 'A flower opens', token='test', session=http)
        self.assertEqual(data, b'original mp4')
        self.assertEqual(fps, 16)
        self.assertEqual(len(preview), 2)
        args, kwargs = http.post.call_args
        self.assertEqual(args[0], MODEL_URL)
        self.assertTrue(kwargs['json']['input']['image'].startswith('data:image/png;base64,'))
        self.assertEqual(kwargs['json']['input']['prompt'], 'A flower opens')
        fetch.assert_called_once_with('https://example.org/video.mp4', timeout=60)

    def test_failed_prediction_is_not_animation(self):
        http = Mock()
        http.post.return_value = response({'id': 'abc123', 'status': 'failed'})
        with self.assertRaisesRegex(RuntimeError, 'failed or was canceled'):
            generate_motion(self.image, 'A flower opens', token='test', session=http)

    def test_image_encoding(self):
        self.assertTrue(image_data_uri(self.image).startswith('data:image/png;base64,'))

    def test_decode_real_mp4(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 16, (256, 256))
            if not writer.isOpened():
                self.skipTest('MP4 encoder unavailable')
            try:
                writer.write(self.image)
                writer.write(255 - self.image)
            finally:
                writer.release()
            frames, fps = decode_video(path.read_bytes())
        self.assertEqual(len(frames), 2)
        self.assertAlmostEqual(fps, 16, places=1)


if __name__ == '__main__':
    unittest.main()

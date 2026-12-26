"""Offline tests for the free LTX video integration."""
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import airdraw.generation.ltx_video as ltx_video


class LtxVideoTests(unittest.TestCase):
    def test_transient_transfer_retries_without_resubmitting_job(self):
        operation = MagicMock(side_effect=[ltx_video.requests.ConnectionError(), 'ok'])
        with patch('airdraw.generation.ltx_video.time.sleep') as sleep:
            result = ltx_video._retry_transfer(operation, time.monotonic() + 30)
        self.assertEqual(result, 'ok')
        self.assertEqual(operation.call_count, 2)
        sleep.assert_called_once()

    def test_non_transient_failure_is_not_retried(self):
        operation = MagicMock(side_effect=ltx_video.requests.HTTPError())
        with self.assertRaises(ltx_video.requests.HTTPError):
            ltx_video._retry_transfer(operation, time.monotonic() + 30)
        operation.assert_called_once()

    def test_prepares_scene_without_stretching(self):
        image = np.full((100, 200, 3), 120, np.uint8)
        png, width, height = ltx_video._prepare_scene(image)
        self.assertTrue(png.startswith(b'\x89PNG'))
        self.assertEqual((width, height), (704, 512))
        with self.assertRaises(ValueError):
            ltx_video._prepare_scene(None)

    def test_rejects_untrusted_video_link(self):
        with self.assertRaises(ltx_video.VideoGenerationError):
            ltx_video._video_url([{'video': {'url': 'https://example.com/file.mp4'}}])

    def test_ltx23_output_link(self):
        url = ltx_video.SPACE_23 + '/gradio_api/file=/tmp/gradio/result.mp4'
        self.assertEqual(ltx_video._video_url([{'url': url}, 42], ltx_video.SPACE_23), url)

    def test_ltx23_request_uses_correct_endpoint(self):
        client = MagicMock()
        upload, job, stream, download = (MagicMock() for _ in range(4))
        upload.json.return_value = ['/tmp/gradio/scene.png']
        job.json.return_value = {'event_id': 'abc123'}
        stream.__enter__.return_value = stream
        stream.iter_lines.return_value = [
            'event: complete',
            'data: [{"url":"https://lightricks-ltx-2-3.hf.space/video.mp4"},42]'
        ]
        download.__enter__.return_value = download
        download.iter_content.return_value = [b'video']
        client.post.side_effect = [upload, job]
        client.get.side_effect = [stream, download]
        image = np.zeros((32, 32, 3), np.uint8)
        with patch('airdraw.generation.generated_video.decode_video', return_value=([image], 24)):
            ltx_video.generate_ai_video(image, 'cat', session=client, provider='ltx23')
        self.assertTrue(client.post.call_args.args[0].endswith('/generate_video'))
        self.assertEqual(len(client.post.call_args.kwargs['json']['data']), 8)

    def test_gradio_job_returns_decoded_video(self):
        client = MagicMock()
        upload, job, stream, download = (MagicMock() for _ in range(4))
        upload.json.return_value = ['/tmp/gradio/scene.png']
        job.json.return_value = {'event_id': 'abc123'}
        stream.__enter__.return_value = stream
        stream.iter_lines.return_value = [
            'event: complete',
            'data: [{"video":{"url":"https://lightricks-ltx-video-distilled.hf.space/video.mp4"}}]'
        ]
        download.__enter__.return_value = download
        download.iter_content.return_value = [b'video']
        client.post.side_effect = [upload, job]
        client.get.side_effect = [stream, download]
        image = np.zeros((32, 32, 3), np.uint8)
        with patch('airdraw.generation.generated_video.decode_video', return_value=([image], 24)):
            data, frames, fps = ltx_video.generate_ai_video(image, 'airplane', session=client)
        self.assertEqual((data, len(frames), fps), (b'video', 1, 24))
        self.assertIn('/gradio_api/call/image_to_video', client.post.call_args.args[0])

    def test_network_failure_is_reported(self):
        client = MagicMock()
        client.post.side_effect = ltx_video.requests.ConnectionError()
        with self.assertRaises(ltx_video.VideoGenerationError):
            ltx_video.generate_ai_video(np.zeros((32, 32, 3), np.uint8), 'cat', session=client)

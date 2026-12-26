import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import requests

import airdraw.generation.direct_generation as direct


class DirectGenerationTests(unittest.TestCase):
    def setUp(self):
        direct._cache.clear()
        self.image = np.full((80, 80, 3), 200, np.uint8)
        cv2.circle(self.image, (40, 40), 15, (0, 220, 255), -1)

    def test_free_image_is_cached_and_copied(self):
        ok, encoded = cv2.imencode('.jpg', self.image)
        response = Mock(status_code=200, headers={'Content-Type': 'image/jpeg'}, content=encoded.tobytes())
        with patch('airdraw.generation.direct_generation.requests.get', return_value=response) as get:
            first, credit = direct.generate_image('flower', self.image)
            first[:] = 0
            second, _ = direct.generate_image('flower', self.image)
        get.assert_called_once()
        self.assertFalse(credit)
        self.assertGreater(second.sum(), 0)

    def test_rate_limit_uses_attributed_reference(self):
        response = Mock(status_code=402)
        with patch('airdraw.generation.direct_generation.requests.get', return_value=response), \
             patch('airdraw.generation.direct_generation.reference_image', return_value=(self.image, 'CC BY 4.0')):
            image, credit = direct.generate_image('flower', self.image)
        self.assertTrue(np.array_equal(image, self.image))
        self.assertEqual(credit, 'CC BY 4.0')
        self.assertFalse(direct._cache)

    def test_failure_keeps_error_when_no_provider_works(self):
        response = Mock(status_code=429)
        with patch('airdraw.generation.direct_generation.requests.get', return_value=response), \
             patch('airdraw.generation.direct_generation.reference_image', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'drawing is still here'):
                direct.generate_image('flower', self.image)

    def test_computer_reference_is_a_desktop(self):
        image, credit = direct.reference_image('computer')
        self.assertGreater(image.size, 0)
        self.assertIn('CC0', credit)
        self.assertIn('monitor', direct.image_subject('computer'))
        self.assertEqual(direct.image_subject('laptop'), 'laptop')

    def test_video_job_contains_motion_and_credit(self):
        import tempfile
        import zipfile
        from pathlib import Path
        from airdraw.generation.video_generation import prepare_video_job
        with tempfile.TemporaryDirectory() as folder:
            job = prepare_video_job('airplane', self.image, Path(folder), credit='CC0')
            with zipfile.ZipFile(job) as bundle:
                self.assertIn('scene.png', bundle.namelist())
                self.assertIn(b'flies forward', bundle.read('prompt.txt'))
                self.assertEqual(bundle.read('credits.txt'), b'CC0')

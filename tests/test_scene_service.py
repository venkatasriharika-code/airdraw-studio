import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from airdraw.generation.scene_service import create_scene, create_text_scene, prepare_sketch_reference, color_layout_hint

class SceneServiceTests(unittest.TestCase):
    def setUp(self):
        self.sketch = np.full((100,100,3),255,np.uint8)
        cv2.circle(self.sketch,(50,50),20,(0,255,255),-1)

    def test_text_provider_uses_anonymous_text_only(self):
        with patch('airdraw.generation.scene_service.FreeAIClient._horde_img2img', return_value=self.sketch) as horde:
            image, provider = create_text_scene(self.sketch, 'A yellow flower')
        self.assertIs(image, self.sketch)
        self.assertEqual(provider, 'AI Horde anonymous')
        self.assertIsNone(horde.call_args.args[0])

    def test_free_queue_failure_is_reported(self):
        with patch('airdraw.generation.scene_service.FreeAIClient._horde_img2img', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'unavailable or busy'):
                create_text_scene(self.sketch, 'A flower')

    def test_sketch_guidance_never_uses_paid_provider(self):
        with patch('airdraw.generation.scene_service.FreeAIClient._horde_img2img',return_value=self.sketch) as horde:
            image, provider=create_scene(self.sketch,'A flower')
        self.assertIs(image,self.sketch)
        self.assertEqual(provider,'AI Horde anonymous')
        self.assertTrue(horde.call_args.args[0].startswith(b'\x89PNG'))
        self.assertEqual(horde.call_args.kwargs['strength'], .42)

    def test_reference_crops_empty_space_without_clipping_ink(self):
        sketch = np.full((200, 300, 3), 255, np.uint8)
        sketch[10:30, 260:290] = (0, 0, 255)
        reference = prepare_sketch_reference(sketch)
        self.assertEqual(reference.shape[0], reference.shape[1])
        self.assertEqual(int(np.sum(reference[:, :, 2] == 255)), reference.shape[0] * reference.shape[1])
        self.assertEqual(int(np.sum(reference[:, :, 1] == 0)), 600)
        with self.assertRaisesRegex(ValueError, 'Draw something'):
            prepare_sketch_reference(np.full((10, 10, 3), 255, np.uint8))

    def test_color_layout_hint_describes_relative_positions(self):
        sketch = np.full((100, 100, 3), 255, np.uint8)
        sketch[10:30, 35:65] = (0, 255, 255)
        sketch[70:90, 35:65] = (0, 180, 0)
        hint = color_layout_hint(sketch)
        self.assertIn('yellow in the upper center', hint)
        self.assertIn('green in the lower center', hint)
        self.assertEqual(color_layout_hint(np.full_like(sketch, 255)), '')

    def test_no_fake_result_on_timeout(self):
        with patch('airdraw.generation.scene_service.FreeAIClient._horde_img2img',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'queue'):
                create_scene(self.sketch,'A flower')

if __name__ == '__main__':
    unittest.main()

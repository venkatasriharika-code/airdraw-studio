import unittest
import numpy as np
from airdraw.gesture.camera_capture import camera_preview, CameraEnhancer

class CameraPreviewTests(unittest.TestCase):
    def test_fill_and_fit_preserve_output_size(self):
        frame = np.full((90,160,3), (20,80,160), np.uint8)
        filled = camera_preview(frame, 100, 100)
        fitted = camera_preview(frame, 100, 100, fill=False)
        self.assertEqual(filled.shape, (100,100,3))
        self.assertEqual(fitted.shape, (100,100,3))
        self.assertTrue(np.all(filled[0,0] == (20,80,160)))
        self.assertTrue(np.all(fitted[0,0] == 0))

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            camera_preview(None,100,100)

    def test_enhancer_preserves_input_and_dimensions(self):
        frame = np.full((360, 640, 3), 55, np.uint8)
        original = frame.copy()
        enhancer = CameraEnhancer()
        result = enhancer.apply(frame)
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.array_equal(frame, original))
        self.assertGreater(float(result.mean()), float(frame.mean()))
        self.assertGreaterEqual(enhancer.gamma, 0.78)

    def test_enhancer_rejects_invalid_frames(self):
        with self.assertRaises(ValueError):
            CameraEnhancer().apply(None)

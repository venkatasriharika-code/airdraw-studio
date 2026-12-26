import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from airdraw.generation.video_consistency import _color_hist, stabilize_frames, stabilize_temporal_colors, stabilize_video
from airdraw.generation.motion_guidance import suggest_subtle_motion


class VideoConsistencyTests(unittest.TestCase):
    def test_zero_strength_preserves_frames(self):
        frame = np.full((32, 32, 3), (20, 90, 180), np.uint8)
        result = list(stabilize_frames([frame], frame, color_strength=0))[0]
        np.testing.assert_array_equal(result, frame)
        self.assertIsNot(result, frame)

    def test_color_correction_never_worsens_histogram_distance(self):
        rng = np.random.default_rng(42)
        reference = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
        frames = [cv2.convertScaleAbs(reference, alpha=1, beta=n) for n in (0, 8, 16)]
        for original, corrected in zip(frames, stabilize_frames(frames, reference)):
            distance = lambda f: cv2.compareHist(_color_hist(reference), _color_hist(f),
                                                  cv2.HISTCMP_BHATTACHARYYA)
            self.assertLessEqual(distance(corrected), distance(original) + 1e-6)
            self.assertEqual(corrected.shape, original.shape)

    def test_invalid_strength_and_reference(self):
        frame = np.zeros((8, 8, 3), np.uint8)
        with self.assertRaises(ValueError):
            list(stabilize_frames([frame], None))
        with self.assertRaises(ValueError):
            list(stabilize_frames([frame], frame, color_strength=2))

    def test_subtle_prompts(self):
        self.assertIn('wings', suggest_subtle_motion('butterfly'))
        self.assertIn('eyes open', suggest_subtle_motion('cat'))

    def test_temporal_color_reduces_flicker_without_changing_luminance(self):
        rng = np.random.default_rng(7)
        lab = np.full((96, 128, 3), (145, 145, 150), np.uint8)
        lab[..., 0] = rng.integers(100, 190, lab.shape[:2], dtype=np.uint8)
        first = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        lab[..., 1] += 6
        second = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        result = list(stabilize_temporal_colors([first, second]))
        np.testing.assert_array_equal(result[0], first)
        a, b, c = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(float)
                   for f in (first, second, result[1])]
        self.assertLess(np.abs(c[8:-8, 8:-8, 1:] - a[8:-8, 8:-8, 1:]).mean(),
                        np.abs(b[8:-8, 8:-8, 1:] - a[8:-8, 8:-8, 1:]).mean())
        self.assertLess(np.abs(c[..., 0] - b[..., 0]).mean(), 2)

    def test_temporal_color_preserves_scene_cuts_and_zero_strength(self):
        first = np.zeros((48, 64, 3), np.uint8)
        second = np.full_like(first, 240)
        result = list(stabilize_temporal_colors([first, second]))
        np.testing.assert_array_equal(result[1], second)
        result = list(stabilize_temporal_colors([first, second], strength=0))
        np.testing.assert_array_equal(result[1], second)
        with self.assertRaises(ValueError):
            list(stabilize_temporal_colors([first], strength=2))

    def test_stabilized_video_is_decodable_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder)/'source.mp4', Path(folder)/'output.mp4'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 24, (128, 96))
            if not writer.isOpened():
                self.skipTest('MP4 encoder unavailable')
            rng = np.random.default_rng(5)
            frame = rng.integers(50, 200, (96, 128, 3), dtype=np.uint8)
            for _ in range(5):
                writer.write(frame)
            writer.release()
            self.assertEqual(stabilize_video(source, output), 5)
            original = output.read_bytes()
            with self.assertRaises(ValueError):
                stabilize_video(source, output)
            self.assertEqual(output.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()

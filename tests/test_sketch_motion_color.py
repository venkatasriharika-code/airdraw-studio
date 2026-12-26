import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from airdraw.generation.sketch_motion_color import SketchMotionColor, color_video, correction_maps, preview_frame, sketch_color_map


class SketchMotionColorTests(unittest.TestCase):
    def setUp(self):
        self.sketch = np.full((80, 80, 3), 255, np.uint8)
        cv2.rectangle(self.sketch, (12, 12), (65, 65), (20, 180, 245), -1)
        self.frame = np.full((100, 120, 3), (45, 65, 75), np.uint8)
        cv2.rectangle(self.frame, (35, 25), (75, 75), (145, 145, 145), -1)
        self.mask = np.zeros(self.frame.shape[:2], np.uint8)
        self.mask[25:76, 35:76] = 1
        self.rect = (30, 20, 50, 60)

    def test_no_color_and_invalid_region_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Add some color'):
            sketch_color_map(np.full_like(self.sketch, 255), (20, 20))
        with self.assertRaises(ValueError):
            SketchMotionColor(self.frame, (0, 0, 50, 60), self.sketch, self.mask)

    def test_color_changes_subject_preserving_background_and_luminance(self):
        tracker = SketchMotionColor(self.frame, self.rect, self.sketch, self.mask)
        result = tracker.render(self.frame, advance=False)
        self.assertLess(np.abs(result[5, 5].astype(int)-self.frame[5, 5]).max(), 4)
        self.assertGreater(int(result[50, 50, 2]), int(result[50, 50, 0]) + 15)
        a = cv2.cvtColor(self.frame, cv2.COLOR_BGR2LAB)
        b = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        self.assertLess(abs(int(a[50, 50, 0])-int(b[50, 50, 0])), 5)

    def test_spatial_map_is_optional_and_contains_multiple_colors(self):
        cv2.rectangle(self.sketch, (45, 12), (65, 65), (230, 60, 20), -1)
        uniform, _ = sketch_color_map(self.sketch, (40, 40))
        spatial, alpha = sketch_color_map(self.sketch, (40, 40), spatial=True)
        np.testing.assert_array_equal(uniform[0, 0], uniform[-1, -1])
        self.assertGreater(float(np.linalg.norm(spatial[20, 2]-spatial[20, -2])), 20)
        self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))

    def test_scene_cut_is_rejected(self):
        tracker = SketchMotionColor(self.frame, self.rect, self.sketch, self.mask)
        with self.assertRaisesRegex(ValueError, 'scene cut'):
            tracker.render(np.full_like(self.frame, 255))

    def test_correction_is_exact_at_keyframe_and_blends_before_it(self):
        class Frames:
            def __init__(inner, count):
                inner.remaining = count

            def read(inner):
                inner.remaining -= 1
                return (True, self.frame.copy()) if inner.remaining >= 0 else (False, None)

            def release(inner):
                pass

        with patch('airdraw.generation.sketch_motion_color.cv2.VideoCapture', side_effect=lambda _: Frames(15)):
            maps = correction_maps('source.mp4', (12, self.rect, self.mask), self.sketch, False)
            self.assertEqual(set(maps), set(range(4, 13)))
            np.testing.assert_array_equal(maps[12][0], self.mask)
            frame = preview_frame('source.mp4', 12)
            tracker = SketchMotionColor(frame, self.rect, self.sketch, self.mask)
            empty = np.zeros_like(self.mask, dtype=np.float32)
            alternate = (empty, empty, np.zeros_like(tracker.chroma))
            before = tracker.mask.copy()
            tracker.render(frame, correction=alternate, correction_weight=.5)
            np.testing.assert_allclose(tracker.mask, before * .5, atol=.1)
            tracker.render(frame, correction=maps[12], correction_weight=1)
            np.testing.assert_array_equal(tracker.mask, self.mask)
            with self.assertRaises(ValueError):
                correction_maps('source.mp4', (20, self.rect, self.mask), self.sketch, False)

    def test_video_export_and_failure_do_not_replace_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'source.mp4', Path(tmp)/'out.mp4'
            writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*'mp4v'), 24, (120, 100))
            if not writer.isOpened():
                self.skipTest('MP4 encoder unavailable')
            for i in range(14):
                writer.write(self.frame)
            writer.release()
            dst.write_bytes(b'existing')
            with self.assertRaises(ValueError):
                color_video(src, dst, self.rect, np.full_like(self.sketch, 255), mask=self.mask)
            self.assertEqual(dst.read_bytes(), b'existing')
            count, fps = color_video(src, dst, self.rect, self.sketch, mask=self.mask)
            self.assertEqual(count, 14)
            self.assertAlmostEqual(fps, 24, places=1)
            self.assertGreater(dst.stat().st_size, 100)
            with self.assertRaises(ValueError):
                color_video(src, src, self.rect, self.sketch, mask=self.mask)


if __name__ == '__main__':
    unittest.main()

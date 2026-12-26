import os
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(os.environ.get('AIRDRAW_ROOT', Path(__file__).resolve().parents[1]))))
import numpy as np
from airdraw.gesture.air_controls import AIR_BAR, AIR_TOOLS, toolbar_index, drawing_point, compose_air_frame
from airdraw.ui.canvas import SketchCanvas


class AirControlsTests(unittest.TestCase):
    def test_toolbar_and_canvas_mapping(self):
        self.assertEqual(toolbar_index(50, 5, 100), 4)
        self.assertIsNone(drawing_point(50, 5, 100))
        self.assertIsNone(toolbar_index(50, 50, 100))
        x, y, n = drawing_point(50, 100*AIR_BAR, 100)
        self.assertEqual((x, y, n), (50, 0, 100))
        self.assertAlmostEqual(drawing_point(50, 99, 100)[1], (99-13)/.87)
        self.assertIsNone(drawing_point(-1, 50, 100))

    def test_overlay_preserves_saved_sketch(self):
        sketch = np.full((100, 100, 3), 255, np.uint8)
        sketch[40:60, 40:60] = (0, 0, 255)
        original = sketch.copy()
        camera = np.full((100, 100, 3), (32, 70, 110), np.uint8)
        view = compose_air_frame(sketch, camera, 100)
        self.assertEqual(view.shape, camera.shape)
        self.assertTrue(np.array_equal(sketch, original))
        self.assertEqual(tuple(view[55, 50]), (0, 0, 255))
        self.assertEqual(tuple(view[20, 20]), (32, 70, 110))

    def test_preview_updates_after_commit_clear_and_direct_edit(self):
        paper = SketchCanvas(256, 256)
        size = (128, 128)
        self.assertTrue(np.all(paper.preview(size) == 255))
        paper.add_point((40, 40), 128, 128)
        self.assertLess(int(paper.preview(size).min()), 255)
        paper.pen_up()
        self.assertLess(int(paper.preview(size).min()), 255)
        paper.clear()
        self.assertTrue(np.all(paper.preview(size) == 255))
        paper.canvas[:] = (10, 20, 30)
        paper.invalidate_preview()
        self.assertEqual(tuple(paper.preview(size)[0, 0]), (10, 20, 30))

    def test_long_air_stroke_is_bounded_and_committed(self):
        paper = SketchCanvas(256, 256)
        for x in range(120):
            paper.add_point((x*2, 100), 256, 256)
            self.assertLess(len(paper.current_stroke), 32)
        paper.pen_up()
        self.assertFalse(paper.is_empty())
        self.assertLess(int(paper.canvas[100, 150].min()), 100)

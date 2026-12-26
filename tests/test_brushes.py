import unittest
import numpy as np
from airdraw.ui.canvas import SketchCanvas
from airdraw.ui.tool_icons import tool_icon

class BrushTests(unittest.TestCase):
    def test_icons_and_sizes(self):
        for name in ('Pen', 'Erase', 'Fill', 'Pencil', 'Marker', 'Brush'):
            image = tool_icon(name)
            self.assertEqual(image.size, (24,24))
            self.assertIsNotNone(image.getbbox())

    def test_brush_settings_apply_to_strokes(self):
        canvas = SketchCanvas(100, 100)
        canvas.thickness = 10
        canvas.brush = 'Pencil'
        self.assertLess(canvas.stroke_settings()[1], 10)
        canvas.brush = 'Marker'
        self.assertGreater(canvas.stroke_settings()[1], 10)
        canvas.add_point((10,10),100,100)
        canvas.add_point((80,80),100,100)
        canvas.pen_up()
        self.assertTrue(np.any(canvas.canvas < 255))

    def test_fill_white_clears_ink_mask(self):
        canvas = SketchCanvas(32,32)
        canvas.flood_fill((10,10),32,32,(0,0,255))
        self.assertFalse(canvas.is_empty())
        canvas.flood_fill((10,10),32,32,(255,255,255))
        self.assertTrue(canvas.is_empty())

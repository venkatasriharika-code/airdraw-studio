import json
import unittest
from pathlib import Path

from airdraw.generation.motion_guidance import suggest_motion


class MotionGuidanceTests(unittest.TestCase):
    def test_actions_follow_subject_type(self):
        examples = {
            'passenger airplane': 'nose-first',
            'sunflower': 'Petals',
            'butterfly': 'Wings',
            'dolphin': 'swims',
            'bicycle': 'Wheels',
            'sailboat': 'bow',
            'cat': 'steps',
            'person': 'weight',
            'waterfall': 'environmental',
            'tennis ball': 'rolls',
            'clock': 'functional parts',
            'carpet': 'remains in place',
            'computer': 'display changes',
            'water bottle': 'liquid settles',
            'spectacles': 'frame and lenses',
            'remote controller': 'press a button',
        }
        for subject, action in examples.items():
            with self.subTest(subject=subject):
                prompt = suggest_motion(subject)
                self.assertIn(action, prompt)
                self.assertIn('fixed camera', prompt)

    def test_unknown_subject_does_not_invent_a_action(self):
        self.assertIn('plausible movement', suggest_motion('abstract sculpture'))
        self.assertNotIn('Wheels', suggest_motion('carpet'))

    def test_notebook_preserves_entire_reference(self):
        from PIL import Image, ImageOps, ImageFilter
        notebook = json.loads((Path(__file__).resolve().parents[1] /
                               'notebooks/airdraw_free_video_kaggle.ipynb').read_text(encoding='utf-8'))
        source = next(''.join(c['source']) for c in notebook['cells']
                      if 'def prepare_scene' in ''.join(c['source']))
        helper = source[source.index('def prepare_scene'):source.index('if not torch.cuda')]
        scope = dict(Image=Image, ImageOps=ImageOps, ImageFilter=ImageFilter)
        exec(helper, scope)
        image = Image.new('RGB', (100, 100), 'white')
        image.putpixel((0, 50), (255, 0, 0))
        result = scope['prepare_scene'](image, (100, 60))
        self.assertEqual(result.size, (100, 60))
        red, green, blue = result.getpixel((20, 30))
        self.assertGreater(red, green)
        self.assertGreater(red, blue)

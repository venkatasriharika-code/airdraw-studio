import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.ui.demo_sketches import make_sample
from airdraw.recognition.personal_sketches import PersonalSketches


class PersonalSketchTests(unittest.TestCase):
    def test_saved_example_matches_and_can_be_cleared(self):
        with tempfile.TemporaryDirectory() as folder:
            store = PersonalSketches(Path(folder)/'examples.json')
            image = make_sample('Sunflower', 256)
            self.assertIsNone(store.match(image))
            store.save(image, 'sunflower')
            self.assertEqual(store.match(image), 'sunflower')
            store.save(image, 'yellow sunflower')
            self.assertEqual(store.match(image), 'yellow sunflower')
            store.clear()
            self.assertIsNone(store.match(image))

    def test_empty_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            store = PersonalSketches(Path(folder)/'examples.json')
            with self.assertRaises(ValueError):
                store.save(make_sample('House', 256), ' ')

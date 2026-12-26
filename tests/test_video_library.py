"""Selection checks for reviewed clips."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.ui.demo_sketches import make_sample
from airdraw.generation.video_library import choose_clip, load_clip


@unittest.skipUnless((Path(__file__).resolve().parents[1] / 'assets/videos/library.json').exists(),
                     'Optional local media is not installed')
class VideoLibraryTests(unittest.TestCase):
    def test_matching_computer_clip_plays(self):
        drawing = make_sample('Computer')
        entry, path = choose_clip('computer', drawing)
        self.assertEqual(entry['subject'], 'computer')
        self.assertTrue(path.is_file())
        result = load_clip('computer', drawing)
        self.assertEqual(result[0], 'Video · Computer')
        self.assertGreater(len(result[1]), 1)

    def test_unknown_subject_does_not_play_unrelated_clip(self):
        self.assertIsNone(choose_clip('apple', make_sample('Computer')))

    def test_yellow_butterfly_rejects_orange_clip(self):
        drawing = make_sample('Sunflower')
        self.assertIsNone(choose_clip('butterfly', drawing))

    def test_path_traversal_is_rejected(self):
        item = {'subject': 'computer', 'file': '../computer.mp4', 'colors': []}
        self.assertIsNone(choose_clip('computer', make_sample('Computer'), [item]))

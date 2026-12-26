import io
import json
import tempfile
import unittest
import zipfile
from contextlib import nullcontext
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from airdraw.generation.motion_reference import FRAME_COUNT, sample_motion_clip


class MotionReferenceTests(unittest.TestCase):
    def make_clip(self, folder):
        path = Path(folder) / 'source.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 24, (96, 64))
        if not writer.isOpened():
            self.skipTest('MP4 encoder unavailable')
        for i in range(80):
            writer.write(np.full((64, 96, 3), i * 3, np.uint8))
        writer.release()
        return path

    def test_sampling_preserves_time_direction_and_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_clip(tmp)
            frames = sample_motion_clip(path, 1)
            self.assertEqual(len(frames), FRAME_COUNT)
            levels = [cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR).mean()
                      for f in frames]
            self.assertGreater(levels[0], 60)
            self.assertGreater(levels[-1], levels[0] + 80)
            self.assertTrue(all(b >= a - 2 for a, b in zip(levels, levels[1:])))
            with self.assertRaises(ValueError):
                sample_motion_clip(path, 3)
            with self.assertRaises(ValueError):
                sample_motion_clip(path, float('nan'))

    def test_export_and_notebook_read_same_sequence(self):
        from airdraw.generation.free_video_job import export_motion_reference
        with tempfile.TemporaryDirectory() as tmp:
            source = self.make_clip(tmp)
            job = Path(tmp) / 'job.zip'
            studio = Mock()
            with patch('airdraw.generation.free_video_job.filedialog.askopenfilename', return_value=str(source)), \
                 patch('airdraw.generation.free_video_job.simpledialog.askfloat', return_value=0), \
                 patch('airdraw.generation.free_video_job.simpledialog.askstring', return_value='Cat turns'), \
                 patch('airdraw.generation.free_video_job.filedialog.asksaveasfilename', return_value=str(job)):
                export_motion_reference(studio, 'cat')
            with zipfile.ZipFile(job) as bundle:
                self.assertEqual(bundle.read('appearance.txt'), b'driven')
                self.assertEqual(len([n for n in bundle.namelist() if n.startswith('motion/')]), 33)
            nb = json.loads((Path(__file__).resolve().parents[1] /
                             'notebooks/airdraw_free_video_kaggle.ipynb').read_text(encoding='utf-8'))
            code = next(''.join(c['source']) for c in nb['cells']
                        if c['cell_type'] == 'code' and 'bundles = sorted' in ''.join(c['source']))
            code = code[code.index('root = Path('):code.index('scene = prepare_scene(scene)')]
            code = code.replace('Path("/kaggle/input")', f'Path({tmp!r})')
            scope = {'Path': Path, 'Image': Image, 'io': io, 'zipfile': zipfile,
                     'prepare_scene': lambda image: image}
            exec(code, scope)
            self.assertEqual(scope['appearance'], 'driven')
            self.assertEqual(len(scope['motion_frames']), 33)
            self.assertEqual(scope['motion_frames'][0].size, (96, 64))

    def test_notebook_passes_motion_sequence_to_conditioning(self):
        nb = json.loads((Path(__file__).resolve().parents[1] /
                         'notebooks/airdraw_free_video_kaggle.ipynb').read_text(encoding='utf-8'))
        code = next(''.join(c['source']) for c in nb['cells']
                    if c['cell_type'] == 'code' and 'prompt = motion +' in ''.join(c['source']))
        code = code[:code.index('out = ')]
        pipe = Mock(return_value=SimpleNamespace(frames=[['generated']]))
        condition = Mock(return_value='condition')
        torch = SimpleNamespace(inference_mode=nullcontext, Generator=Mock())
        refs = [object() for _ in range(FRAME_COUNT)]
        scope = dict(motion='Cat turns', appearance='driven', motion_frames=refs,
                     pipe=pipe, LTXVideoCondition=condition, torch=torch)
        exec(code, scope)
        condition.assert_called_once_with(video=refs, frame_index=0, strength=0.9)
        self.assertEqual(pipe.call_args.kwargs['conditions'], ['condition'])
        self.assertEqual(pipe.call_args.kwargs['num_frames'], FRAME_COUNT)
        self.assertEqual(scope['frames'], ['generated'])


if __name__ == '__main__':
    unittest.main()

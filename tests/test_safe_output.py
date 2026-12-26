import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from airdraw.generation.safe_output import write_bytes_atomic


class SafeOutputTests(unittest.TestCase):
    def test_replace_and_failed_write_preserve_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'result.bin'
            path.write_bytes(b'original')
            with patch('airdraw.generation.safe_output.os.fsync', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    write_bytes_atomic(path, b'new')
            self.assertEqual(path.read_bytes(), b'original')
            self.assertEqual(list(Path(folder).iterdir()), [path])
            write_bytes_atomic(path, b'new')
            self.assertEqual(path.read_bytes(), b'new')


    def test_job_bundle_preserves_existing_file_on_failure(self):
        import zipfile
        from airdraw.generation.free_video_job import write_job_bundle
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'job.zip'
            path.write_bytes(b'original')
            files = {'scene.png': b'image', 'prompt.txt': 'Cat turns'}
            with patch('airdraw.generation.safe_output.os.fsync', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    write_job_bundle(path, files)
            self.assertEqual(path.read_bytes(), b'original')
            write_job_bundle(path, files)
            with zipfile.ZipFile(path) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertEqual(bundle.read('prompt.txt'), b'Cat turns')


if __name__ == '__main__':
    unittest.main()

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch
import cv2
import numpy as np
from airdraw.gesture.camera_capture import tracking_frame, open_camera
from airdraw.generation.free_footage import search, download

class FreeWorkflowTests(unittest.TestCase):
    def test_camera_reports_actual_resolution_and_tracking_is_bounded(self):
        frame=np.full((720,1280,3),100,np.uint8)
        camera=Mock()
        camera.isOpened.return_value=True
        camera.read.return_value=(True,frame)
        with patch('airdraw.gesture.camera_capture.cv2.VideoCapture',return_value=camera) as capture:
            cap,_,size=open_camera('Auto')
        self.assertIs(cap,camera)
        self.assertEqual(size,(1280,720))
        self.assertEqual(tracking_frame(frame).shape,(360,640,3))
        self.assertIn(cv2.CAP_PROP_FRAME_WIDTH, capture.call_args.args[2])
        self.assertIn(1280, capture.call_args.args[2])

    def test_1080p_snapshot_export_preserves_native_frame(self):
        from airdraw.gesture.camera_capture import export_camera_frame
        native=np.full((720,1280,3),100,np.uint8)
        result=export_camera_frame(native,'1080p export')
        self.assertEqual(result.shape,(1080,1920,3))
        self.assertEqual(native.shape,(720,1280,3))
        self.assertEqual(export_camera_frame(native,'Auto').shape,native.shape)
        square=export_camera_frame(np.full((480,480,3),100,np.uint8),'1080p export')
        self.assertEqual(square.shape,(1080,1920,3))
        self.assertTrue(np.all(square[:,0]==0))

    def test_search_filters_and_keeps_attribution(self):
        response=Mock()
        good = {
            'mime':'video/webm', 'size':100, 'url':'https://upload.wikimedia.org/plane.webm',
            'descriptionurl':'https://commons.wikimedia.org/wiki/File:Plane.webm',
            'extmetadata': {'LicenseShortName':{'value':'CC BY-SA 4.0'},
                'LicenseUrl':{'value':'https://creativecommons.org/licenses/by-sa/4.0/'},
                'Artist':{'value':'<b>Creator</b>'}}}
        bad = {'mime':'video/webm','size':100,'url':'https://example.com/bad.webm'}
        response.json.return_value = {'query': {'pages': {
            '1': {'title':'File:Plane.webm', 'imageinfo':[good]},
            '2': {'title':'File:Bad.webm', 'imageinfo':[bad]}}}}
        session=Mock(); session.get.return_value=response
        items=search('plane',session)
        self.assertEqual(len(items),1)
        self.assertIn('Creator',items[0]['credit'])
        self.assertIn('creativecommons.org',items[0]['credit'])

    def test_download_rejects_untrusted_host(self):
        with self.assertRaisesRegex(ValueError,'Invalid'):
            download({'url':'https://example.com/video.webm'})

    def test_busy_search_falls_back_to_title_lookup(self):
        busy = Mock()
        busy.json.return_value = {'error': {'code': 'cirrussearch-too-busy-error'}}
        listing = Mock()
        listing.json.return_value = {'query': {'allimages': [
            {'title': 'File:Plane.webm', 'mime': 'video/webm', 'size': 100}]}}
        metadata = Mock()
        metadata.json.return_value = {'query': {'pages': {'1': {
            'title': 'File:Plane.webm', 'imageinfo': [{
                'mime': 'video/webm', 'size': 100, 'url': 'https://upload.wikimedia.org/plane.webm',
                'descriptionurl': 'https://commons.wikimedia.org/wiki/File:Plane.webm',
                'extmetadata': {'LicenseShortName': {'value': 'CC BY 4.0'}}}]}}}}
        session = Mock()
        session.get.side_effect = [busy, listing, metadata]
        self.assertEqual(search('plane', session)[0]['title'], 'Plane.webm')

    def test_job_bundle_and_notebook(self):
        from airdraw.generation.free_video_job import export_job
        image=np.zeros((32,32,3),np.uint8)
        studio=Mock()
        studio.last_still=(3,image,'plane'); studio.revision=3
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'job.zip')
            with patch('airdraw.generation.free_video_job.simpledialog.askstring',return_value='Plane flies'), \
                 patch('airdraw.generation.free_video_job.filedialog.asksaveasfilename',return_value=path):
                export_job(studio,'plane')
            with zipfile.ZipFile(path) as z:
                self.assertEqual(set(z.namelist()),{'scene.png','prompt.txt'})
                self.assertEqual(z.read('prompt.txt'),b'Plane flies')
        nb=json.loads((Path(__file__).resolve().parents[1]/'notebooks/airdraw_free_video_kaggle.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),'<notebook>','exec')

    def test_notebook_reads_zip_and_extracted_inputs(self):
        from PIL import Image
        import io
        nb=json.loads((Path(__file__).resolve().parents[1]/'notebooks/airdraw_free_video_kaggle.ipynb').read_text(encoding='utf-8'))
        code=next(''.join(c['source']) for c in nb['cells']
                  if c['cell_type']=='code' and 'bundles = sorted' in ''.join(c['source']))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            buf=io.BytesIO()
            Image.new('RGB',(64,64),'yellow').save(buf,format='PNG')
            bundle=root/'job.zip'
            with zipfile.ZipFile(bundle,'w') as z:
                z.writestr('scene.png',buf.getvalue())
                z.writestr('prompt.txt','Petals sway')
            # The notebook uses pathlib.Path for the input root.
            code=code[code.index('root = Path('):code.index('scene = prepare_scene')]
            code=code.replace('Path("/kaggle/input")',f"Path({str(root)!r})")
            scope={'Path':Path, 'Image':Image, 'io':io, 'zipfile':zipfile}
            exec(code,scope)
            self.assertEqual(scope['motion'],'Petals sway')
            bundle.unlink()
            (root/'scene.png').write_bytes(buf.getvalue())
            (root/'prompt.txt').write_text('Plane flies',encoding='utf-8')
            scope={'Path':Path, 'Image':Image, 'io':io, 'zipfile':zipfile}
            exec(code,scope)
            self.assertEqual(scope['motion'],'Plane flies')

    def test_motion_suggestions_match_objects(self):
        from airdraw.generation.free_video_job import suggest_motion
        self.assertIn('flies',suggest_motion('passenger airplane'))
        self.assertIn('Petals',suggest_motion('sunflower'))
        self.assertNotIn('road',suggest_motion('carpet'))

    def test_appearance_priority_job_and_notebook(self):
        from airdraw.generation.free_video_job import export_job
        studio = Mock()
        studio.last_still = (1, np.zeros((32, 32, 3), np.uint8), 'cat')
        studio.revision = 1
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / 'job.zip'
            with patch('airdraw.generation.free_video_job.simpledialog.askstring', return_value='Cat breathes gently'), \
                 patch('airdraw.generation.free_video_job.filedialog.asksaveasfilename', return_value=str(job)):
                export_job(studio, 'cat', preserve_appearance=True)
            with zipfile.ZipFile(job) as bundle:
                self.assertEqual(bundle.read('appearance.txt'), b'anchored')
                self.assertEqual(set(bundle.namelist()), {'scene.png', 'prompt.txt', 'appearance.txt'})
            nb = json.loads((Path(__file__).resolve().parents[1] /
                             'notebooks/airdraw_free_video_kaggle.ipynb').read_text(encoding='utf-8'))
            code = next(''.join(c['source']) for c in nb['cells']
                        if c['cell_type'] == 'code' and 'bundles = sorted' in ''.join(c['source']))
            code = code[code.index('root = Path('):code.index('scene = prepare_scene')]
            code = code.replace('Path("/kaggle/input")', f'Path({tmp!r})')
            import io
            from PIL import Image
            scope = {'Path': Path, 'Image': Image, 'io': io, 'zipfile': zipfile}
            exec(code, scope)
            self.assertEqual(scope['appearance'], 'anchored')
            job.unlink()
            (Path(tmp) / 'scene.png').write_bytes(cv2.imencode('.png', np.zeros((8, 8, 3), np.uint8))[1].tobytes())
            (Path(tmp) / 'prompt.txt').write_text('Cat breathes', encoding='utf-8')
            (Path(tmp) / 'appearance.txt').write_text('unknown', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Unknown appearance'):
                exec(code, scope)


    def test_reference_photo_export(self):
        from airdraw.generation.free_video_job import export_job
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            photo=Path(tmp)/'reference.png'
            job=Path(tmp)/'job.zip'
            cv2.imwrite(str(photo),np.full((64,96,3),120,np.uint8))
            studio=Mock()
            with patch('airdraw.generation.free_video_job.filedialog.askopenfilename',return_value=str(photo)), \
                 patch('airdraw.generation.free_video_job.simpledialog.askstring',return_value='Plane flies left'), \
                 patch('airdraw.generation.free_video_job.filedialog.asksaveasfilename',return_value=str(job)):
                export_job(studio,'plane',reference_file=True)
            with zipfile.ZipFile(job) as bundle:
                self.assertEqual(bundle.read('prompt.txt'),b'Plane flies left')
                self.assertTrue(bundle.read('scene.png').startswith(bytes([137,80,78,71])))

    def test_reverse_video_keeps_frames_in_reverse_order(self):
        from airdraw.generation.video_reversal import reverse_ai_video
        from airdraw.generation.generated_video import decode_video
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.mp4'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),12,(128,96))
            if not writer.isOpened():
                self.skipTest('MP4 encoder unavailable')
            for color in [(20,20,220),(20,180,20),(220,20,20)]:
                frame=np.full((96,128,3),color,np.uint8)
                writer.write(frame)
            writer.release()
            from scripts.audit_video import audit_video
            audit = audit_video(path)
            self.assertEqual(audit['frames_read'], 3)
            self.assertFalse(audit['near_static'])
            original,_=decode_video(path.read_bytes())
            data,frames,fps=reverse_ai_video(path.read_bytes())
            self.assertTrue(data)
            self.assertAlmostEqual(fps,12,places=1)
            self.assertEqual(len(frames),len(original))
            self.assertLess(float(np.abs(frames[0].astype(float)-original[-1]).mean()),8)
            self.assertLess(float(np.abs(frames[-1].astype(float)-original[0]).mean()),8)


if __name__=='__main__':
    unittest.main()

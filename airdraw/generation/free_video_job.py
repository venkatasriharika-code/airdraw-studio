"""Export a scene for a one-off free GPU experiment and import its generated video."""
import zipfile
from airdraw.generation.motion_guidance import suggest_motion, suggest_subtle_motion
from pathlib import Path
import cv2
import numpy as np
from tkinter import filedialog, simpledialog, messagebox


def write_job_bundle(path, files):
    import io
    from airdraw.generation.safe_output import write_bytes_atomic
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    write_bytes_atomic(path, data.getvalue())


def export_motion_reference(studio, subject):
    from airdraw.generation.motion_reference import sample_motion_clip
    path = filedialog.askopenfilename(parent=studio.root,
        filetypes=[('Video clips', '*.mp4 *.webm *.mov *.avi *.ogv')])
    if not path:
        return
    start = simpledialog.askfloat('Clip start', 'Start time in seconds',
                                  initialvalue=0, minvalue=0, parent=studio.root)
    if start is None:
        return
    frames = sample_motion_clip(path, start)
    motion = simpledialog.askstring('Describe reference motion',
        'Describe the visible action. The clip supplies appearance and motion.',
        initialvalue=f'The {subject} follows the visible action. Preserve its colors, markings and anatomy.',
        parent=studio.root)
    if not motion or not motion.strip():
        return
    output = filedialog.asksaveasfilename(parent=studio.root, defaultextension='.zip',
        filetypes=[('Video job bundle', '*.zip')])
    if not output:
        return
    image = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_COLOR)
    ok, scene = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('Could not encode the reference scene.')
    files = {'scene.png': scene.tobytes(), 'prompt.txt': motion.strip(),
             'appearance.txt': 'driven'}
    files.update({f'motion/{i:03d}.jpg': frame for i, frame in enumerate(frames)})
    write_job_bundle(output, files)
    studio.status.configure(text='Motion reference job exported. Upload only clips you may share.')


def export_job(studio, subject, reference_file=False, preserve_appearance=False):
    if reference_file:
        path = filedialog.askopenfilename(parent=studio.root,
            filetypes=[('Reference images','*.png *.jpg *.jpeg *.webp')])
        if not path:
            return
        source = Path(path)
        if source.stat().st_size > 20 * 1024 * 1024:
            raise ValueError('Reference image must be under 20 MB.')
        image = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Could not read the reference image.')
        h, w = image.shape[:2]
        if max(h, w) > 1536:
            scale = 1536 / max(h, w)
            image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        still = studio.last_still
        if not still or still[0] != studio.revision or still[2] != subject.casefold():
            messagebox.showinfo('AI video', 'Create an AI image for this sketch first, or choose a reference photo.', parent=studio.root)
            return
        image = still[1]
    motion = simpledialog.askstring('Describe motion', 'Describe motion and direction (left or right in the image).',
                                    initialvalue=(suggest_subtle_motion(subject) if preserve_appearance
                                                  else suggest_motion(subject)),
                                    parent=studio.root)
    if not motion or not motion.strip():
        return
    path = filedialog.asksaveasfilename(parent=studio.root, defaultextension='.zip',
                                       filetypes=[('Video job bundle','*.zip')])
    if not path:
        return
    ok, image = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('Could not encode the scene.')
    files = {'scene.png': image.tobytes(), 'prompt.txt': motion.strip()}
    if preserve_appearance:
        files['appearance.txt'] = 'anchored'
    write_job_bundle(path, files)
    studio.status.configure(text='Video job exported. Use the included Kaggle notebook.')


def import_video(studio, stabilize=False):
    if studio.busy:
        return
    path = filedialog.askopenfilename(parent=studio.root, filetypes=[('MP4 video','*.mp4')])
    if not path:
        return
    credit = getattr(studio, 'pending_video_credit', '') if Path(path).name.lower() == 'airdraw_motion.mp4' else ''
    import threading
    studio.busy = True
    studio.status.configure(text='Importing and checking AI video…')
    def work():
        try:
            from airdraw.generation.generated_video import decode_video
            from scripts.audit_video import audit_video
            p = Path(path)
            if p.stat().st_size > 64*1024*1024:
                raise ValueError('Video must be under 64 MB.')
            data = p.read_bytes()
            if stabilize:
                import tempfile
                from airdraw.generation.video_consistency import stabilize_video
                with tempfile.TemporaryDirectory() as folder:
                    output = Path(folder) / 'stabilized.mp4'
                    stabilize_video(p, output)
                    if output.stat().st_size > 64*1024*1024:
                        raise ValueError('Stabilized video exceeds 64 MB.')
                    data = output.read_bytes()
            frames, fps = decode_video(data)
            title = 'Color-stabilized AI video' if stabilize else 'Imported AI video'
            entry = (title, frames, data, fps, '.mp4', credit) if credit else (title, frames, data, fps)
            studio.events.put(('result', entry))
            try:
                audit = audit_video(p)
                if audit['near_static']:
                    studio.events.put(('video_audit', 'Low frame change detected · Review playback.'))
            except (OSError, ValueError, cv2.error):
                pass
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            studio.events.put(('error', 'Video import failed: ' + str(exc)))
        finally:
            studio.events.put(('done', None))
    threading.Thread(target=work, daemon=True).start()

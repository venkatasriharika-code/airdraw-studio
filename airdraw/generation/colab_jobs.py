"""Create and import files for the free Colab image and video workflow."""
from pathlib import Path

import cv2
import numpy as np

from airdraw.generation.free_video_job import write_job_bundle
from airdraw.generation.motion_guidance import suggest_motion


def write_colab_job(path, sketch, subject):
    if sketch is None or sketch.ndim != 3 or sketch.shape[2] != 3 or not sketch.size:
        raise ValueError('Draw something first.')
    if not np.any(sketch < 245):
        raise ValueError('Draw something first.')
    subject = ' '.join(subject.split())[:100]
    if not subject:
        raise ValueError('Enter the object name first.')
    ok, encoded = cv2.imencode('.png', sketch)
    if not ok:
        raise ValueError('Could not encode the drawing.')
    prompt = (f'Photorealistic {subject}, natural lighting, realistic materials. '
              'Preserve the composition, shape and colors of the reference drawing.')
    write_job_bundle(path, {'sketch.png': encoded.tobytes(), 'prompt.txt': prompt,
                            'motion.txt': suggest_motion(subject)})


def export_colab_job(studio):
    from tkinter import filedialog
    studio.lift()
    if studio.paper.is_empty():
        studio.status.configure(text='Draw something first.')
        return
    subject = studio.subject.get().strip()
    if not subject:
        studio.status.configure(text='Recognize the drawing or enter its name first.')
        return
    path = filedialog.asksaveasfilename(parent=studio.root, defaultextension='.zip',
                                       filetypes=[('Colab job', '*.zip')])
    if not path:
        return
    try:
        write_colab_job(path, studio.paper.get_sketch(), subject)
        studio.status.configure(text='Colab job saved · ' + str(path))
    except (OSError, ValueError, cv2.error) as exc:
        studio.status.configure(text='Colab export failed · ' + str(exc))


def import_colab_image(studio):
    from tkinter import filedialog
    path = filedialog.askopenfilename(parent=studio.root,
                                      filetypes=[('Image', '*.png *.jpg *.jpeg *.webp')])
    if not path:
        return
    try:
        source = Path(path)
        if source.stat().st_size > 20 * 1024 * 1024:
            raise ValueError('Image must be under 20 MB.')
        image = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Could not read the image.')
        subject = studio.subject.get().strip().casefold()
        if subject:
            studio.last_still = (studio.revision, image, subject)
            studio.last_still_credit = ''
        studio.gallery.append(('Imported AI image', [image]))
        del studio.gallery[:-8]
        studio.index = -1
        studio.browse(0)
        studio.show_view('result')
        studio.status.configure(text='AI image imported.')
    except (OSError, ValueError, cv2.error) as exc:
        studio.status.configure(text='Image import failed · ' + str(exc))

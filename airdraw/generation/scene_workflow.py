"""Realistic scene creation followed by semantic image-to-video generation."""
import os
import re
import threading
import tkinter as tk

import cv2
from PIL import Image, ImageTk
from airdraw.ui.studio_ui import BG, PANEL, TEXT, MUTED, ACCENT, button


def matches(name, words):
    return any(re.search(r'\b' + re.escape(word) + r's?\b', name) for word in words)


def motion_example(subject):
    from airdraw.generation.motion_guidance import suggest_motion
    return suggest_motion(subject)


def scene_example(subject):
    name = subject.lower().strip()
    setting = ''
    if matches(name, ('airplane', 'aeroplane', 'aircraft', 'plane', 'jet')):
        setting = ' The aircraft is airborne against a blue sky with soft clouds.'
    elif matches(name, ('flower', 'sunflower', 'tulip', 'rose')):
        setting = ' The flower is outdoors in soft daylight with a natural garden background.'
    return (f'A photorealistic {subject}. Preserve the sketch design, proportions '
            f'and colors.{setting}')


def open_video_options(studio, subject, sketch):
    studio.video_dialog_open = True
    dialog = tk.Toplevel(studio.root)
    dialog.title('Create a realistic motion video')
    dialog.configure(bg=BG)
    dialog.transient(studio.root)
    dialog.resizable(False, False)
    dialog.grab_set()
    revision = studio.revision
    reference = [studio.last_still[1] if studio.last_still and studio.last_still[0] == revision
                 and studio.last_still[2] == subject.casefold() else None]
    tk.Label(dialog, text='Create a realistic motion video', bg=BG, fg=TEXT,
             font=('Segoe UI', 16, 'bold')).pack(anchor='w', padx=20, pady=(14, 5))
    tk.Label(dialog, text='1  Describe the realistic scene', bg=BG, fg=MUTED).pack(anchor='w', padx=20)
    scene = tk.Text(dialog, width=58, height=3, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                    relief='flat', wrap='word')
    scene.insert('1.0', scene_example(subject))
    scene.pack(padx=20, pady=4, fill='x')
    preview = tk.Label(dialog, bg=PANEL, fg=MUTED, text='Realistic scene preview', width=32, height=5)
    preview.pack(fill='x', padx=20, pady=4)
    def display(image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        picture = Image.fromarray(rgb)
        picture.thumbnail((390, 150))
        preview.photo = ImageTk.PhotoImage(picture)
        preview.configure(image=preview.photo, text='', width=0, height=0)
    if reference[0] is not None:
        display(reference[0])
    notice = tk.Label(dialog, bg=BG, fg=MUTED, wraplength=430, justify='left')
    notice.pack(anchor='w', padx=20)
    tk.Label(dialog, text='2  Describe the actual movement', bg=BG, fg=MUTED).pack(anchor='w', padx=20, pady=(8, 2))
    motion = tk.Text(dialog, width=58, height=4, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                     relief='flat', wrap='word')
    motion.insert('1.0', motion_example(subject))
    motion.pack(padx=20, pady=4, fill='x')
    tk.Label(dialog, text='Scene and video generation may send data to Replicate and use paid credits. '
                          'Without a Replicate token, scene creation uses the configured image provider.',
             bg=BG, fg=MUTED, wraplength=430, justify='left').pack(anchor='w', padx=20, pady=5)
    row = tk.Frame(dialog, bg=BG)
    row.pack(fill='x', padx=20, pady=12)
    def close():
        studio.video_dialog_open = False
        studio.scene_update = None
        dialog.grab_release()
        dialog.destroy()
    def update(image=None, error=None):
        if error:
            notice.configure(text=error, fg='#ffb3a8')
            create.configure(state='normal')
            return
        reference[0] = image
        display(image)
        notice.configure(text='Scene ready. Review it, then generate motion.', fg=MUTED)
        create.configure(state='normal')
        submit_button.configure(state='normal')
    studio.scene_update = update
    def create_scene():
        prompt = scene.get('1.0', 'end').strip()
        if not prompt:
            notice.configure(text='Describe the scene first.', fg='#ffb3a8')
            return
        if studio.busy:
            return
        reference[0] = None
        create.configure(state='disabled')
        submit_button.configure(state='disabled')
        notice.configure(text='Generating realistic scene…', fg=MUTED)
        studio.busy = True
        def work():
            try:
                from airdraw.generation.scene_service import create_scene
                image, info = create_scene(sketch, prompt)
                if image is None or 'coloured-sketch fallback' in (info or ''):
                    raise RuntimeError(info or 'No realistic scene was returned.')
                studio.events.put(('scene_ready', (revision, subject, image)))
            except Exception as exc:
                studio.events.put(('scene_failed', str(exc)))
            finally:
                studio.events.put(('done', None))
        threading.Thread(target=work, daemon=True).start()
    def submit():
        prompt = motion.get('1.0', 'end').strip()
        if reference[0] is None or not prompt:
            notice.configure(text='Create a realistic scene and describe the movement first.', fg='#ffb3a8')
            return
        if not (os.environ.get('REPLICATE_API_TOKEN') or os.environ.get('REPLICATE_API_KEY')):
            notice.configure(text='Set REPLICATE_API_TOKEN and restart AirDraw.', fg='#ffb3a8')
            return
        image = reference[0].copy()
        close()
        studio.start_motion_video(image, prompt)
    create = button(row, 'Create scene', create_scene, ACCENT, side='left', padx=3)
    submit_button = button(row, 'Generate video', submit, ACCENT, side='left', padx=3)
    submit_button.configure(state='normal' if reference[0] is not None else 'disabled')
    button(row, 'Cancel', close, side='right', padx=3)
    if reference[0] is not None:
        notice.configure(text='Existing generated image loaded. Review it before generating motion.')
    dialog.protocol('WM_DELETE_WINDOW', close)
    dialog.update_idletasks()
    w, h = dialog.winfo_reqwidth(), dialog.winfo_reqheight()
    x = studio.root.winfo_rootx() + (studio.root.winfo_width()-w)//2
    y = studio.root.winfo_rooty() + (studio.root.winfo_height()-h)//2
    dialog.geometry(f'+{max(0,min(x,dialog.winfo_screenwidth()-w))}+{max(0,min(y,dialog.winfo_screenheight()-h))}')

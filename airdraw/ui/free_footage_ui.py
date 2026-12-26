"""Free footage picker. Network requests run outside the Tk event loop."""
from airdraw.paths import PROJECT_ROOT
import threading
import tkinter as tk
from tkinter import ttk
import cv2
from airdraw.generation.free_footage import search, download


def open_free_footage(studio, subject, sketch=None):
    if studio.video_dialog_open:
        return
    dialog = tk.Toplevel(studio.root)
    dialog.title('AirDraw · Video options')
    dialog.geometry('720x650')
    dialog.minsize(660, 540)
    dialog.transient(studio.root)
    studio.video_dialog_open = True
    studio.lift()
    query = tk.StringVar(value=subject)
    status = tk.StringVar(value='Search Wikimedia Commons for real footage. No sketch is uploaded.')
    ttk.Label(dialog, text='Generate an AI video on Kaggle', font=('Segoe UI', 12, 'bold')).pack(anchor='w', padx=14, pady=(12,2))
    ttk.Label(dialog, text='Create an AI image first, or use a reference photo. Export a job, run the notebook, then import the MP4.',
              wraplength=630).pack(anchor='w', padx=14, pady=(0,6))
    ai_tools = ttk.Frame(dialog)
    ai_tools.pack(fill='x', padx=14, pady=(0,10))
    preserve_appearance = tk.BooleanVar(value=False)
    ttk.Checkbutton(dialog, text='Prioritize appearance for subtle motion (may reduce movement)',
                    variable=preserve_appearance).pack(anchor='w', padx=14, pady=(0,6))
    stabilize_import = tk.BooleanVar(value=False)
    ttk.Checkbutton(dialog, text='Reduce color flicker on import locally (silent output)',
                    variable=stabilize_import).pack(anchor='w', padx=14, pady=(0,6))
    reference_row = ttk.Frame(dialog)
    reference_row.pack(fill='x', padx=14, pady=(0,8))
    def export_motion():
        from airdraw.generation.free_video_job import export_motion_reference
        try:
            export_motion_reference(studio, subject)
        except (OSError, ValueError, RuntimeError) as exc:
            status.set(str(exc))
    ttk.Button(reference_row, text='Use motion clip', command=export_motion).pack(side='left')
    ttk.Label(reference_row, text='  Uses the clip’s appearance and movement.').pack(side='left')
    def color_clip():
        from tkinter import filedialog, simpledialog
        from airdraw.generation.sketch_motion_color import preview_frame, color_video, initial_mask
        from airdraw.ui.motion_region_ui import select_region, edit_mask
        if sketch is None:
            status.set('Draw and color a sketch first.')
            return
        try:
            from airdraw.generation.sketch_motion_color import sketch_color_map
            sketch_color_map(sketch, (32, 32))
            source = filedialog.askopenfilename(parent=dialog,
                filetypes=[('Video clips', '*.mp4 *.webm *.mov *.avi *.ogv')])
            if not source:
                return
            frame = preview_frame(source)
            rect = select_region(dialog, frame)
            if not rect:
                return
            mask = edit_mask(dialog, frame, initial_mask(frame, rect), rect)
            if mask is None:
                return
            spatial = match_positions.get()
            correction = None
            if correct_tracking.get():
                index = simpledialog.askinteger('Correction frame',
                    'Choose a later frame to reselect the subject (1–239).',
                    initialvalue=24, minvalue=1, maxvalue=239, parent=dialog)
                if index is None:
                    return
                later = preview_frame(source, index)
                later_rect = select_region(dialog, later)
                if not later_rect:
                    return
                later_mask = edit_mask(dialog, later, initial_mask(later, later_rect), later_rect)
                if later_mask is None:
                    return
                correction = (index, later_rect, later_mask)
            output = filedialog.asksaveasfilename(parent=dialog, defaultextension='.mp4',
                filetypes=[('MP4 video', '*.mp4')])
            if not output:
                return
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            status.set(str(exc))
            return
        import threading
        studio.busy = True
        studio.status.configure(text='Applying sketch colors to the selected subject…')
        close()
        def work():
            try:
                from pathlib import Path
                from airdraw.generation.generated_video import decode_video
                count, fps = color_video(source, output, rect, sketch, mask=mask, spatial=spatial,
                                         correction=correction)
                path = Path(output)
                if path.stat().st_size > 64 * 1024 * 1024:
                    raise ValueError('Saved clip is too large for Studio preview.')
                data = path.read_bytes()
                frames, fps = decode_video(data)
                studio.events.put(('result', ('Sketch-colored real clip', frames, data, fps)))
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                studio.events.put(('error', 'Color transfer failed: ' + str(exc)))
            finally:
                studio.events.put(('done', None))
        threading.Thread(target=work, daemon=True).start()
    color_row = ttk.Frame(dialog)
    color_row.pack(fill='x', padx=14, pady=(0,8))
    match_positions = tk.BooleanVar(value=False)
    ttk.Button(color_row, text='Color real clip from sketch · local', command=color_clip).pack(side='left')
    ttk.Label(color_row, text='  First 240 frames · silent MP4').pack(side='left')
    ttk.Checkbutton(dialog, text='Approximate color positions from sketch',
                    variable=match_positions).pack(anchor='w', padx=14, pady=(0,6))
    correct_tracking = tk.BooleanVar(value=False)
    ttk.Checkbutton(dialog, text='Correct tracking at a later frame',
                    variable=correct_tracking).pack(anchor='w', padx=14, pady=(0,6))
    ttk.Separator(dialog).pack(fill='x', padx=14)
    ttk.Label(dialog, text='Search freely licensed real footage', font=('Segoe UI', 12, 'bold')).pack(anchor='w', padx=14, pady=(10,4))
    row = ttk.Frame(dialog)
    row.pack(fill='x', padx=14)
    entry = ttk.Entry(row, textvariable=query)
    entry.pack(side='left', fill='x', expand=True)
    listing = tk.Listbox(dialog, height=12, exportselection=False)
    listing.pack(fill='both', expand=True, padx=14, pady=8)
    ttk.Label(dialog, textvariable=status, wraplength=575).pack(anchor='w', padx=14)
    items = []
    def close():
        studio.video_dialog_open = False
        studio.footage_update = None
        dialog.destroy()
    def update(kind, value):
        nonlocal items
        if kind == 'results':
            items = value
            listing.delete(0, 'end')
            for item in items:
                listing.insert('end', item['title'])
            if items:
                listing.selection_set(0)
            status.set(f'{len(items)} licensed clips found. Select one to preview.')
        elif kind == 'ready':
            close()
            studio.events.put(('result', value))
        else:
            status.set(str(value)[:180])
        search_button.configure(state='normal')
        preview_button.configure(state='normal')
    def selected_credit(event=None):
        selected = listing.curselection()
        if selected and selected[0] < len(items):
            status.set(items[selected[0]]['credit'][:260])
    listing.bind('<<ListboxSelect>>', selected_credit)
    studio.footage_update = update
    def run(kind, fn):
        search_button.configure(state='disabled')
        preview_button.configure(state='disabled')
        status.set('Searching…' if kind == 'results' else 'Downloading and decoding…')
        def work():
            try:
                value = fn()
                studio.events.put(('footage_ui', (update, kind, value)))
            except Exception as exc:
                studio.events.put(('footage_ui', (update, 'error', str(exc))))
        threading.Thread(target=work, daemon=True).start()
    def do_search():
        q = query.get().strip()
        if q:
            run('results', lambda: search(q))
    def preview():
        selected = listing.curselection()
        if selected:
            item = items[selected[0]]
            run('ready', lambda: download(item))
    search_button = ttk.Button(row, text='Search', command=do_search)
    search_button.pack(side='right', padx=(6,0))
    preview_button = ttk.Button(dialog, text='Open selected clip', command=preview)
    preview_button.pack(side='right', padx=14, pady=12)
    def export(reference=False):
        from airdraw.generation.free_video_job import export_job
        try:
            export_job(studio, subject, reference_file=reference,
                       preserve_appearance=preserve_appearance.get())
        except (OSError, ValueError, RuntimeError) as exc:
            status.set(str(exc))
    def import_result():
        from airdraw.generation.free_video_job import import_video
        stabilize = stabilize_import.get()
        close()
        import_video(studio, stabilize=stabilize)
    ttk.Button(ai_tools, text='Export AI video job', command=export).pack(side='left')
    ttk.Button(ai_tools, text='Use reference photo', command=lambda: export(True)).pack(side='left', padx=6)
    ttk.Button(ai_tools, text='Import AI video', command=import_result).pack(side='left', padx=6)
    def video_guide():
        from tkinter import messagebox
        from pathlib import Path
        notebook = PROJECT_ROOT / 'notebooks' / 'airdraw_free_video_kaggle.ipynb'
        messagebox.showinfo('Free AI video · guide',
            '1. Create an AI image, or select Use reference photo.\n'
            '2. Export the AI video job as a ZIP.\n'
            '3. In Kaggle, import this notebook and attach the ZIP as a private dataset:\n'
            + str(notebook) + '\n'
            '4. Enable Internet and a free GPU, then Save & Run All.\n'
            '5. Download airdraw_motion.mp4 from the completed run.\n'
            '6. Return here and select Import AI video.\n\n'
            'Kaggle GPU availability and quota vary. Stop interactive sessions when done.',
            parent=dialog)
    ttk.Button(dialog, text='Free AI video · setup guide', command=video_guide).pack(
        anchor='w', padx=14, pady=(0,6))
    dialog.protocol('WM_DELETE_WINDOW', close)
    entry.bind('<Return>', lambda event: do_search())
    entry.focus_set()

"""Select the moving subject in the first frame of a local clip."""
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np


def select_region(parent, frame):
    dialog = tk.Toplevel(parent)
    dialog.title('Select the subject')
    dialog.transient(parent)
    h, w = frame.shape[:2]
    scale = min(1, 720 / w, 480 / h)
    dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(
        (dw, dh), Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(image, master=dialog)
    ttk.Label(dialog, text='Drag a box around the moving subject, leaving a little background.').pack(
        padx=12, pady=8)
    canvas = tk.Canvas(dialog, width=dw, height=dh, highlightthickness=0, cursor='crosshair')
    canvas.pack(padx=12)
    canvas.create_image(0, 0, image=photo, anchor='nw')
    state = {'start': None, 'box': None, 'result': None}

    def point(event):
        return max(0, min(dw-1, event.x)), max(0, min(dh-1, event.y))

    def begin(event):
        state['start'] = point(event)
        canvas.delete('selection')

    def drag(event):
        if state['start'] is None:
            return
        x, y = state['start']
        a, b = point(event)
        canvas.delete('selection')
        canvas.create_rectangle(x, y, a, b, outline='#b79aff', width=2, tags='selection')
        state['box'] = (min(x, a), min(y, b), max(x, a), max(y, b))

    def accept():
        if not state['box']:
            return
        x1, y1, x2, y2 = state['box']
        x1, x2 = max(1, round(x1*w/dw)), min(w-1, round(x2*w/dw))
        y1, y2 = max(1, round(y1*h/dh)), min(h-1, round(y2*h/dh))
        if x2-x1 < 8 or y2-y1 < 8:
            return
        state['result'] = (x1, y1, x2-x1, y2-y1)
        dialog.destroy()

    canvas.bind('<ButtonPress-1>', begin)
    canvas.bind('<B1-Motion>', drag)
    canvas.bind('<ButtonRelease-1>', drag)
    buttons = ttk.Frame(dialog)
    buttons.pack(pady=8)
    ttk.Button(buttons, text='Use selection', command=accept).pack(side='left', padx=4)
    ttk.Button(buttons, text='Cancel', command=dialog.destroy).pack(side='left', padx=4)
    dialog.grab_set()
    dialog.wait_window()
    return state['result']


def edit_mask(parent, frame, mask, rect):
    """Let the user remove background or add missed subject pixels."""
    dialog = tk.Toplevel(parent)
    dialog.title('Refine subject selection')
    dialog.transient(parent)
    h, w = frame.shape[:2]
    scale = min(1, 720 / w, 480 / h)
    dw, dh = max(1, round(w*scale)), max(1, round(h*scale))
    current = (mask > 0).astype(np.uint8)
    original = current.copy()
    mode = tk.StringVar(value='erase')
    brush = tk.IntVar(value=18)
    result = []
    last = [None]
    ttk.Label(dialog, text='Purple marks the selected subject. Paint away background or add missing areas.').pack(padx=12, pady=8)
    canvas = tk.Canvas(dialog, width=dw, height=dh, highlightthickness=0, cursor='crosshair')
    canvas.pack(padx=12)
    image_id = canvas.create_image(0, 0, anchor='nw')
    def redraw():
        view = frame.copy()
        tinted = cv2.addWeighted(view, .55, np.full_like(view, (220, 70, 175)), .45, 0)
        view[current > 0] = tinted[current > 0]
        image = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)).resize((dw, dh), Image.Resampling.LANCZOS)
        canvas.photo = ImageTk.PhotoImage(image, master=dialog)
        canvas.itemconfigure(image_id, image=canvas.photo)
    def paint(event):
        p = (max(0, min(w-1, round(event.x*w/dw))), max(0, min(h-1, round(event.y*h/dh))))
        value = 0 if mode.get() == 'erase' else 1
        cv2.line(current, last[0] or p, p, value, max(1, round(brush.get()*w/dw)))
        x, y, rw, rh = rect
        current[:y] = 0
        current[y+rh:] = 0
        current[:, :x] = 0
        current[:, x+rw:] = 0
        last[0] = p
        redraw()
    def accept():
        if current.sum() >= 25:
            result.append(current.copy())
            dialog.destroy()
    canvas.bind('<ButtonPress-1>', paint)
    canvas.bind('<B1-Motion>', paint)
    canvas.bind('<ButtonRelease-1>', lambda event: last.__setitem__(0, None))
    tools = ttk.Frame(dialog)
    tools.pack(pady=8)
    ttk.Radiobutton(tools, text='Remove', variable=mode, value='erase').pack(side='left')
    ttk.Radiobutton(tools, text='Add', variable=mode, value='add').pack(side='left')
    ttk.Spinbox(tools, from_=4, to=80, textvariable=brush, width=4).pack(side='left', padx=6)
    def reset():
        current[:] = original
        redraw()
    ttk.Button(tools, text='Reset', command=reset).pack(side='left', padx=4)
    ttk.Button(tools, text='Use mask', command=accept).pack(side='left', padx=4)
    ttk.Button(tools, text='Cancel', command=dialog.destroy).pack(side='left', padx=4)
    redraw()
    dialog.grab_set()
    dialog.wait_window()
    return result[0] if result else None

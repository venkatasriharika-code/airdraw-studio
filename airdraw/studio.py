"""AirDraw desktop studio. All Tk updates happen on the main thread."""
from airdraw.paths import PROJECT_ROOT
import os
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, colorchooser, messagebox, simpledialog

import cv2
import numpy as np
from PIL import Image, ImageTk
from airdraw.ui.canvas import SketchCanvas
from airdraw.gesture.air_controls import AIR_BAR, AIR_TOOLS, toolbar_index, drawing_point, compose_air_frame

ROOT = PROJECT_ROOT
from airdraw.ui.studio_ui import BG, PANEL, TEXT as INK, MUTED, ACCENT, EDGE as SOFT


def label(parent, text, size=10, color=INK, **opts):
    item = tk.Label(parent, text=text, bg=parent['bg'], fg=color,
                    font=('Segoe UI', size, 'bold' if size >= 13 else 'normal'), **opts)
    item.pack(anchor='w', pady=4)
    return item


def button(parent, name, command, bg=SOFT, **pack):
    item = tk.Button(parent, text=name, command=command, bg=bg, fg=INK,
                     activebackground='#5045a2', activeforeground='white',
                     font=('Segoe UI', 10, 'bold'), relief='flat', bd=0,
                     padx=10, pady=5, cursor='hand2')
    item.pack(**(pack or dict(fill='x', pady=3)))
    return item


def record_camera_status(state, **details):
    """Store camera diagnostics without saving any camera images."""
    import json
    from airdraw.generation.safe_output import write_bytes_atomic
    try:
        data = dict(state=state, process_id=os.getpid(), **details)
        write_bytes_atomic(ROOT/'camera_status.json', json.dumps(data, indent=2).encode('utf-8'))
    except OSError:
        pass


def show(widget, frame):
    if widget.winfo_width() < 8 or widget.winfo_height() < 8:
        return
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.thumbnail((max(1, widget.winfo_width()), max(1, widget.winfo_height())))
    widget.photo = ImageTk.PhotoImage(image)
    widget.configure(image=widget.photo, text='', width=0, height=0)


class Studio:
    def __init__(self, root):
        self.root = root
        self.paper = SketchCanvas()
        self.history, self.redo, self.gallery = [], [], []
        self.gallery_credits = {}
        self.last_still_credit = ''
        self.pending_video_credit = ''
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.stop.set()
        self.camera_thread = None
        self.frames = queue.Queue(1)
        self.stroke_samples = queue.Queue(512)
        self.busy = self.identifying = self.drawing = False
        self.index = self.tick = self.revision = 0
        self.classifier = None
        self.identify_cache = None
        self.last_still = None
        self.pending_generation = None
        self.generation_started = None
        self.image_status = tk.StringVar(value='')
        self.brush_choice = tk.StringVar(value='Pen')
        self.video_dialog_open = False
        self.scene_update = None
        self.auto_job = None
        self.air_frame = None
        self.last_air_paint = 0.0
        from airdraw.ui.smoothing import OneEuroFilter2D
        self.air_filter = OneEuroFilter2D(min_cutoff=1.5, beta=4.0)
        self.tracking_fps = 0.0
        self.paint_job = None
        self.last_preview = 0.0
        self.last_air_draw = 0.0
        self.air_stroke_active = False
        self.pinch_enabled = True
        self.air_enabled = tk.BooleanVar(value=True)
        self.camera_mode = tk.StringVar(value='Auto')
        self.camera_fill = tk.BooleanVar(value=True)
        self.camera_enhance = tk.BooleanVar(value=True)
        from airdraw.gesture.camera_capture import CameraEnhancer
        self.preview_enhancer = CameraEnhancer()
        self.last_camera_frame = None
        self.camera_toolbar_key = None
        self.camera_retry_job = None
        self.camera_retries = 0
        self.camera_failed = False
        self.camera_snapshot = None
        self.air_hover = None
        self.air_hover_since = 0.0
        self.air_hover_fired = False
        self.awaiting_suggestions = False
        self.air_block_until_exit = False
        self.subject = tk.StringVar()
        from airdraw.ui.studio_ui import build
        build(self)
        root.bind('<Control-z>', lambda e: self.restore(self.history, self.redo))
        root.bind('<Control-y>', lambda e: self.restore(self.redo, self.history))
        root.bind('<F11>', lambda e: root.attributes('-fullscreen', not root.attributes('-fullscreen')))
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.poll()

    def select(self, tool):
        self.lift()
        self.tool = tool
        for name, b in self.tools.items():
            b.configure(bg=ACCENT if name == tool else SOFT)

    def set_brush(self, name):
        self.lift()
        self.brush_choice.set(name)
        self.paper.brush = name
        for brush, button in self.brush_buttons.items():
            button.configure(bg=ACCENT if brush == name else SOFT)
        self.select('Pen')

    def color(self, value=None):
        value = value or colorchooser.askcolor(parent=self.root)[1]
        if value:
            if self.tool != 'Fill':
                self.select('Pen')
            self.paper.set_color(bytes.fromhex(value[1:])[::-1])
            self.swatch.configure(bg=value, fg='black' if sum(self.paper.current_color)>390 else 'white')

    def camera_mouse(self, event):
        """Map clicks on the live preview to the drawing canvas."""
        if self.last_camera_frame is None or self.stop.is_set():
            return
        h, w = self.last_camera_frame.shape[:2]
        vw, vh = self.preview.winfo_width(), self.preview.winfo_height()
        scale = (max if self.camera_fill.get() else min)(vw/w, vh/h)
        if scale <= 0:
            return
        x = (event.x - (vw-w*scale)/2) / (w*scale)
        y = (event.y - (vh-h*scale)/2) / (h*scale)
        if 0 <= x < 1 and 0 <= y < 1:
            self.point(x*1000, y*1000, 1000)
        else:
            self.lift()

    def open_drawing_window(self):
        popup = getattr(self, 'drawing_popup', None)
        if popup is not None and popup.winfo_exists():
            popup.lift()
            return
        popup = tk.Toplevel(self.root)
        popup.title('Your drawing')
        popup.geometry('520x520')
        self.drawing_popup = popup
        self.drawing_popup_label = tk.Label(popup, bg='white')
        self.drawing_popup_label.pack(fill='both', expand=True)
        def redraw(event=None):
            w, h = self.drawing_popup_label.winfo_width(), self.drawing_popup_label.winfo_height()
            if w >= 8 and h >= 8:
                show(self.drawing_popup_label, self.paper.get_sketch())
        self.drawing_popup_label.bind('<Configure>', redraw)
        def close():
            self.drawing_popup = None
            popup.destroy()
        popup.protocol('WM_DELETE_WINDOW', close)
        self.root.after_idle(redraw)

    def paint(self, event=None):
        if self.view == 'camera':
            self.update_camera_drawing()
            return
        w, h = self.area.winfo_width(), self.area.winfo_height()
        self.side = max(1, min(w,h)-24)
        self.x, self.y = (w-self.side)//2, (h-self.side)//2
        live = (self.air_enabled.get() and self.air_frame is not None and
                not self.stop.is_set() and self.side >= 16)
        if live:
            bar = max(1, round(self.side * AIR_BAR))
            ink = self.paper.preview((self.side, self.side-bar))
            img = compose_air_frame(ink, np.full((self.side,self.side,3), 255, np.uint8), self.side)
            self.last_air_paint = time.monotonic()
        else:
            img = self.paper.preview((self.side, self.side))
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.area.delete('scene', 'air_toolbar', 'live_border')
        self.area.create_image(self.x,self.y,image=self.photo,anchor='nw',tags='scene')
        if live:
            self.draw_air_toolbar()
            self.area.create_rectangle(self.x, self.y, self.x+self.side, self.y+self.side,
                                       outline='#a78bfa', width=2, tags='live_border')
        self.area.tag_raise('cursor')

    def request_paint(self):
        if self.paint_job is None:
            def render():
                self.paint_job = None
                self.paint()
            self.paint_job = self.root.after(16, render)

    def toggle_air_view(self):
        self.lift()
        self.reset_air_hover()
        self.paint()

    def reset_air_hover(self):
        self.air_hover = None
        self.air_hover_fired = False
        self.air_block_until_exit = False

    def draw_air_toolbar(self):
        bar = max(1, round(self.side * AIR_BAR))
        self.area.create_rectangle(self.x, self.y, self.x+self.side, self.y+bar,
                                   fill=BG, outline='', tags='air_toolbar')
        if self.awaiting_suggestions and self.guesses:
            cell = self.side / len(self.guesses)
            for i, (name, score) in enumerate(self.guesses):
                cx = self.x + (i+.5)*cell
                self.area.create_text(cx, self.y+bar/2, text=f'{i+1}. {name.title()}',
                                      fill='#a78bfa' if i == self.air_hover else '#f3f5fc',
                                      font=('Segoe UI', max(7, min(11, int(bar*.20))), 'bold'),
                                      tags='air_toolbar')
            return
        cell = self.side / len(AIR_TOOLS)
        for i, (name, color) in enumerate(AIR_TOOLS):
            cx, cy = self.x+(i+.5)*cell, self.y+bar/2
            radius = max(2, min(cell*.32, bar*.32))
            if color:
                self.area.create_oval(cx-radius, cy-radius, cx+radius, cy+radius,
                                      fill=color, outline='#f3f5fc', tags='air_toolbar')
            elif name in ('Pen', 'Erase', 'Fill'):
                from PIL import ImageTk
                from airdraw.ui.tool_icons import tool_icon
                if not hasattr(self, '_air_icons'):
                    self._air_icons = {}
                icon_size = max(12, int(radius*1.7))
                key = (name, icon_size)
                if key not in self._air_icons:
                    self._air_icons[key] = ImageTk.PhotoImage(tool_icon(name, icon_size), master=self.root)
                self.area.create_image(cx, cy, image=self._air_icons[key], tags='air_toolbar')
            else:
                self.area.create_text(cx, cy, text=name, fill='#f3f5fc',
                                      font=('Segoe UI', max(7, min(11, int(bar*.20))), 'bold'),
                                      tags='air_toolbar')
            if i == self.air_hover:
                progress = min(1, (time.monotonic()-self.air_hover_since)/.7)
                left = self.x+i*cell+3
                self.area.create_rectangle(left, self.y+bar-4, left+(cell-6)*progress,
                                           self.y+bar-2, fill='#a78bfa', outline='', tags='air_toolbar')

    def handle_air_point(self, x, y, size):
        if self.view not in ('canvas', 'camera'):
            self.show_view('canvas')
        suggestions = self.awaiting_suggestions and bool(self.guesses)
        index = toolbar_index(x, y, size, len(self.guesses) if suggestions else len(AIR_TOOLS))
        if self.air_block_until_exit:
            if index is not None:
                return
            self.air_block_until_exit = False
        if index is not None:
            self.lift()
            if self.air_hover != index:
                self.air_hover, self.air_hover_since = index, time.monotonic()
                self.air_hover_fired = False
            elif not self.air_hover_fired and time.monotonic()-self.air_hover_since >= .7:
                if suggestions:
                    name = self.guesses[index][0]
                    self.choose(index)
                    self.air_block_until_exit = True
                else:
                    name, color = AIR_TOOLS[index]
                    if color:
                        self.color(color)
                    else:
                        self.select(name)
                self.air_hover_fired = True
                self.status.configure(text=name + ' selected with your finger.')
            return
        self.reset_air_hover()
        point = drawing_point(x, y, size)
        if point:
            self.point(*self.smooth_air_point(point))
        else:
            self.lift()

    def smooth_air_point(self, point, timestamp=None):
        x, y, size = point
        if size <= 0:
            return point
        sx, sy = self.air_filter((x / size, y / size), t=timestamp)
        return max(0, min(size-1, sx*size)), max(0, min(size-1, sy*size)), size

    def lift(self):
        self.air_stroke_active = False
        self.air_filter.reset()
        if self.drawing:
            self.paper.pen_up()
            self.drawing = False
            self.paint()
            self.schedule_identify()

    def schedule_identify(self):
        if self.auto_job is not None:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None
        if self.paper.is_empty() or self.subject.get().strip():
            return
        revision = self.revision
        def run():
            self.auto_job = None
            if revision != self.revision or self.drawing or self.video_dialog_open:
                return
            if self.subject.get().strip():
                return
            if self.identifying:
                self.schedule_identify()
            else:
                self.identify(auto=True)
        self.auto_job = self.root.after(850, run)

    def changed(self):
        self.identify_cache = None
        if self.auto_job is not None:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None
        self.revision += 1
        self.awaiting_suggestions = False
        self.subject.set('')
        self.guesses = []
        for b in self.choices:
            b.configure(text='—')

    def correct_shapes(self):
        from airdraw.recognition.shape_correction import correct_shapes
        self.lift()
        image, count = correct_shapes(self.paper.canvas)
        if not count:
            self.status.configure(text='No clear shapes found to straighten.')
            return
        self.remember()
        self.paper.canvas[:] = image
        self.paper.mask[:] = np.any(image < 248, axis=2).astype('uint8') * 255
        self.paper.invalidate_preview()
        self.paint()
        self.update_camera_drawing()
        self.status.configure(text=f'Straightened {count} shape(s). Undo to revert.')

    def remember(self):
        self.history.append(self.paper.canvas.copy())
        del self.history[:-16]
        self.redo.clear()
        self.changed()

    def restore(self, source, dest):
        self.show_view('canvas')
        self.lift()
        if source:
            dest.append(self.paper.canvas.copy())
            self.paper.canvas[:] = source.pop()
            self.paper.invalidate_preview()
            self.paper.mask[:] = np.any(self.paper.canvas < 248, axis=2).astype('uint8') * 255
            self.changed()
            self.paint()
            self.schedule_identify()

    def clear(self):
        if self.stop.is_set():
            self.show_view('canvas')
        self.lift()
        if not self.paper.is_empty():
            self.remember()
            self.paper.clear()
            self.paint()
            self.render_camera_preview()

    def load_sample(self, name):
        from airdraw.ui.demo_sketches import make_sample
        self.show_view('canvas')
        self.lift()
        self.remember()
        self.paper.clear()
        self.paper.canvas[:] = make_sample(name)
        self.paper.invalidate_preview()
        self.paper.mask[:] = np.any(self.paper.canvas < 248, axis=2).astype('uint8') * 255
        self.paint()
        self.subject.set(name.lower())
        self.status.configure(text=name + ' sample loaded · Undo restores your previous drawing.')

    def mouse(self, event):
        if self.stop.is_set():
            self.point(event.x-self.x, event.y-self.y, self.side)

    def point(self,x,y,n):
        if self.view not in ('canvas', 'camera'):
            self.show_view('canvas')
        if not (0 <= x < n and 0 <= y < n):
            self.lift()
            return
        if not self.drawing:
            self.remember()
            self.drawing = True
            self.paper.thickness = self.size.get()
            if self.tool == 'Fill':
                self.paper.flood_fill((x,y),n,n,self.paper.current_color)
        if self.tool != 'Fill':
            self.paper.add_point((x,y),n,n,erase=self.tool=='Erase')
        self.request_paint()
    def camera(self):
        self.lift()
        if self.camera_retry_job is not None:
            self.root.after_cancel(self.camera_retry_job)
            self.camera_retry_job = None
            self.camera_retries = 0
            self.cam.configure(text='Start hand drawing')
            return
        if not self.stop.is_set():
            self.camera_retries = 0
            self.stop.set()
            self.cam.configure(text='Stopping…')
            return
        if self.camera_thread and self.camera_thread.is_alive():
            return
        self.camera_snapshot = None
        self.camera_failed = False
        self.camera_preview_verified = False
        record_camera_status('connecting')
        self.stop.clear()
        self.requested_camera_mode = self.camera_mode.get()
        self.show_view('camera')
        self.cam.configure(text='Stop camera')
        self.gesture.configure(text='Connecting…')
        self.camera_thread = threading.Thread(target=self.capture, daemon=True)
        self.camera_thread.start()

    def capture(self):
        cap = tracker = None
        try:
            from airdraw.gesture.camera_capture import open_camera, tracking_frame, is_blank_frame
            cap, first, (width, height) = open_camera(self.requested_camera_mode)
            self.events.put(('camera_info', (width, height)))
            record_camera_status('opened', width=width, height=height)
            # Display the camera immediately while the hand models initialize.
            first = cv2.flip(first, 1)
            try:
                self.frames.put_nowait((first, None, None, None, True))
            except queue.Full:
                pass
            from airdraw.gesture.gesture_machine import GestureStateMachine
            machine = GestureStateMachine()
            # Camera frames must continue while the hand model initializes.
            tracker_ready = queue.Queue(1)
            stop, events = self.stop, self.events
            def initialize_tracker():
                try:
                    from airdraw.gesture.hand_tracker import HandTracker
                    hand_tracker = HandTracker()
                    if stop.is_set():
                        hand_tracker.close()
                    else:
                        tracker_ready.put(hand_tracker)
                except Exception as exc:
                    events.put(('error', 'Hand tracking unavailable: ' + str(exc)))
            threading.Thread(target=initialize_tracker, daemon=True).start()
            last_snapshot = 0.0
            last_frame = None
            blank_frames = 0
            while not self.stop.is_set():
                if tracker is None:
                    try:
                        tracker = tracker_ready.get_nowait()
                    except queue.Empty:
                        pass
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Camera unavailable. Check camera permissions or use mouse mode.')
                if is_blank_frame(frame):
                    blank_frames += 1
                    if blank_frames >= 15:
                        raise RuntimeError('Camera is sending blank frames. Check the lens shutter and other camera apps.')
                    continue
                blank_frames = 0
                frame = cv2.flip(frame,1)
                now = time.monotonic()
                if last_frame is not None and now > last_frame:
                    rate = 1 / (now - last_frame)
                    self.tracking_fps = rate if not self.tracking_fps else .9*self.tracking_fps + .1*rate
                last_frame = now
                if now - last_snapshot >= .2:
                    self.camera_snapshot = frame.copy()
                    last_snapshot = now
                h,w = frame.shape[:2]
                n = min(h,w)
                x,y = (w-n)//2,(h-n)//2
                try:
                    results = tracker.process(tracking_frame(frame)) if tracker else None
                    hands = tracker.get_landmarks(results,frame.shape) if tracker else []
                except Exception as exc:
                    self.events.put(('error', 'Hand tracking unavailable: ' + str(exc)))
                    if tracker:
                        tracker.close()
                    tracker = machine = None
                    results, hands = None, []
                pts = hands[0] if hands else None
                # Drawing must respond to the current frame. The temporal
                # classifier can lag behind a newly extended index finger.
                if machine:
                    machine.pinch_enabled = self.pinch_enabled
                geometric = machine.classify(pts) if hands and machine else None
                name = geometric
                action = machine.update(pts,gesture=name) if machine else None
                if tracker:
                    frame = tracker.draw_landmarks(frame,results)
                tip = ((pts[4][0] + pts[8][0]) / 2, (pts[4][1] + pts[8][1]) / 2) if hands and name == 'PINCH' else (pts[8] if hands else None)
                point = (tip[0] / w * 1000, tip[1] / h * 1000, 1000) if tip else None
                air = True
                if isinstance(action, str):
                    if action != 'pen_up':
                        self.events.put(('gesture_action', action))
                    action = None
                # Preserve hand positions independently of the latest-only
                # camera preview queue. Rendering may skip preview frames.
                if isinstance(action, tuple) and point is not None:
                    sample = (time.monotonic(), point)
                    try:
                        self.stroke_samples.put_nowait(sample)
                    except queue.Full:
                        try:
                            self.stroke_samples.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self.stroke_samples.put_nowait(sample)
                        except queue.Full:
                            pass
                preview = frame.copy()
                packet = (preview, name, action, point, air)
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.frames.put_nowait(packet)
                except queue.Full:
                    pass
        except Exception as exc:
            record_camera_status('failed', error=str(exc))
            self.events.put(('camera_failed', str(exc)))
        finally:
            if cap is not None:
                cap.release()
            if tracker:
                tracker.close()
            if 'tracker_ready' in locals():
                try:
                    tracker_ready.get_nowait().close()
                except queue.Empty:
                    pass
            self.events.put(('off',None))

    def identify(self, auto=False):
        self.lift()
        if self.auto_job is not None:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None
        if self.paper.is_empty():
            self.status.configure(text='Draw something first.')
            return False
        if self.identifying:
            return False
        revision = self.revision
        previous_subject = self.subject.get()
        if self.identify_cache and self.identify_cache[0] == revision:
            _, best, confidence, guesses = self.identify_cache
            self.events.put(('identified', (revision, best, confidence, guesses, auto, previous_subject)))
            return True
        self.identifying = True
        sketch = self.paper.get_sketch()
        self.status.configure(text='Recognizing…')
        events, classifier = self.events, self.classifier
        def work():
            try:
                from airdraw.recognition.sketch_classifier import SketchClassifier
                local_classifier = classifier
                if local_classifier is None:
                    local_classifier = SketchClassifier(str(ROOT/'models/checkpoints/sketch_classifier_best.pth'))
                    events.put(('classifier_ready', local_classifier))
                best, confidence = local_classifier.classify(sketch)
                guesses = list(local_classifier.top_predictions[:3]) if best else []
                events.put(('identified', (revision, best, confidence, guesses, auto, previous_subject)))
            except Exception as exc:
                events.put(('error', 'Recognition failed: ' + str(exc)))
            finally:
                events.put(('identify_done', None))
        threading.Thread(target=work, daemon=True).start()
        return True

    def choose(self,i):
        if i < len(self.guesses):
            self.subject.set(self.guesses[i][0])
            self.awaiting_suggestions = False
            self.reset_air_hover()
            self.paint()

    def teach_example(self):
        self.lift()
        if self.paper.is_empty():
            self.status.configure(text='Draw something before saving an example.')
            return
        label = simpledialog.askstring('Save personal example',
            'What is this drawing? It will be saved locally for future suggestions.',
            initialvalue=self.subject.get(), parent=self.root)
        if label is None:
            return
        from airdraw.recognition.personal_sketches import PersonalSketches
        try:
            PersonalSketches().save(self.paper.get_sketch(), label)
            self.identify_cache = None
            self.subject.set(label.strip())
            self.status.configure(text='Personal example saved on this computer.')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.configure(text='Could not save example: ' + str(exc)[:90])

    def clear_examples(self):
        if not messagebox.askyesno('Clear personal examples',
                'Remove all locally saved personal sketch examples?', parent=self.root):
            return
        from airdraw.recognition.personal_sketches import PersonalSketches
        try:
            PersonalSketches().clear()
            self.identify_cache = None
            self.status.configure(text='Personal examples cleared.')
        except OSError as exc:
            self.status.configure(text='Could not clear examples: ' + str(exc)[:90])

    def animate_sketch(self):
        """Create a local camera-movement preview without sending the sketch."""
        self.lift()
        if self.paper.is_empty():
            self.status.configure(text='Draw something first.')
            return
        from airdraw.ui.demo_sketches import animate
        frames = animate(self.paper.get_sketch())
        self.events.put(('result', ('Local sketch animation', frames)))

    def render_camera_preview(self, event=None):
        if self.view != 'camera' or self.last_camera_frame is None:
            return
        from airdraw.gesture.camera_capture import camera_preview
        w, h = self.preview.winfo_width(), self.preview.winfo_height()
        if w < 2 or h < 2:
            return
        from airdraw.gesture.air_controls import overlay_camera_ink
        source = self.last_camera_frame
        sh, sw = source.shape[:2]
        scale = min(1.0, max(w / sw, h / sh))
        iw, ih = max(1, round(sw * scale)), max(1, round(sh * scale))
        frame = camera_preview(source, w, h, self.camera_fill.get())
        ink = camera_preview(self.paper.preview((iw, ih)), w, h, self.camera_fill.get())
        frame = overlay_camera_ink(frame, ink)
        if self.camera_enhance.get():
            frame = self.preview_enhancer.apply(frame)
        self.preview.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.preview.configure(image=self.preview.photo, text='', width=1, height=1)
        if not getattr(self, 'camera_preview_verified', False):
            self.camera_preview_verified = True
            record_camera_status('preview_rendered', width=w, height=h)

    def update_camera_drawing(self):
        if self.view != 'camera':
            return
        frame = self.paper.preview((150, 150))
        show(self.camera_drawing, frame)
        popup = getattr(self, 'drawing_popup', None)
        if popup is not None and popup.winfo_exists():
            show(self.drawing_popup_label, self.paper.get_sketch())

    def refresh_camera_toolbar(self):
        if self.view != 'camera':
            return
        suggestions = self.awaiting_suggestions and bool(self.guesses)
        key = (tuple(name for name, _ in self.guesses) if suggestions else None, self.air_hover)
        if key == self.camera_toolbar_key:
            return
        self.camera_toolbar_key = key
        for i, widget in enumerate(self.camera_tool_buttons):
            if suggestions:
                if i >= len(self.guesses):
                    widget.pack_forget()
                    continue
                name = self.guesses[i][0]
                widget.configure(image='', text=name.title(), bg=ACCENT if i == self.air_hover else SOFT,
                                 command=lambda n=i: self.choose(n))
            else:
                name, color = AIR_TOOLS[i]
                widget.configure(image=self.tool_images[name] if not color else self.color_icons[color],
                                 text='' if color or name in self.tool_images else name,
                                 bg=ACCENT if i == self.air_hover else SOFT,
                                 command=(lambda c=color: self.color(c)) if color else
                                         (lambda n=name: self.select(n)))
            widget.pack(side='left', expand=True, fill='x', padx=1)

    def show_view(self, view):
        # Keep the live camera visible while it is running. Results remain
        # available in the results panel beside the camera.
        if not self.stop.is_set() and view != 'camera':
            view = 'camera'
        if view == 'camera' and self.stop.is_set():
            self.status.configure(text='Start hand drawing first.')
            return
        if view != 'camera':
            self.lift()
        self.area.pack_forget()
        self.area.place_forget()
        self.result_view.pack_forget()
        self.result_view.place_forget()
        self.camera_panel.pack_forget()
        self.camera_panel.place_forget()
        self.camera_drawing_panel.pack_forget()
        self.view = view
        if view == 'camera':
            self.camera_panel.pack(fill='both', expand=True)
            self.camera_toolbar_key = None
            self.refresh_camera_toolbar()
            self.update_camera_drawing()
            self.root.after_idle(self.render_camera_preview)
            self.root.after_idle(self.update_camera_drawing)
        elif view == 'result':
            self.result_view.pack(fill='both', expand=True)
            if not self.gallery:
                self.full_result.configure(image='', text='Create an image or open a video to preview it here.',
                                           width=0, height=0)
            self.last_render = None
        else:
            self.area.pack(fill='both', expand=True)
            self.paint()

    def open_result_window(self):
        """Enlarge the selected result while leaving the live camera visible."""
        if not self.gallery:
            self.status.configure(text='Generate a result first.')
            return
        if self.stop.is_set():
            self.show_view('result')
            return
        popup = getattr(self, 'result_popup', None)
        if popup is not None and popup.winfo_exists():
            popup.lift()
            return
        popup = tk.Toplevel(self.root)
        popup.title('AirDraw result')
        popup.geometry('720x540')
        popup.configure(bg=PANEL)
        self.result_popup = popup
        self.result_popup_label = tk.Label(popup, bg=PANEL)
        self.result_popup_label.pack(fill='both', expand=True)
        def close_popup():
            self.result_popup = None
            popup.destroy()
        popup.protocol('WM_DELETE_WINDOW', close_popup)

    def refresh_result_preview(self):
        """Render immediately when a result arrives or its preview is resized."""
        if not self.gallery:
            return
        frame = self.gallery[self.index][1][0]
        if self.view == 'result' or self.result_view.winfo_manager():
            show(self.full_result, frame)

    def show_image_beside_camera(self):
        """Keep the live camera visible alongside the full generated image."""
        if self.view != 'camera' or not self.gallery:
            return
        self.camera_panel.pack_forget()
        self.result_view.pack_forget()
        top = self.workspace_bar.winfo_y() + self.workspace_bar.winfo_height() + 6
        self.camera_panel.place(relx=0, y=top, relwidth=.5, relheight=1, height=-top)
        self.result_view.place(relx=.5, y=top, relwidth=.5, relheight=1,
                               x=4, width=-4, height=-top)
        self.root.after_idle(self.refresh_result_preview)

    def show_result_beside_drawing(self):
        """Show the canvas and the result together when the camera is stopped."""
        if not self.gallery:
            return
        self.result_view.pack_forget()
        self.area.pack_forget()
        top = self.workspace_bar.winfo_y() + self.workspace_bar.winfo_height() + 6
        self.area.place(relx=0, y=top, relwidth=.5, relheight=1, height=-top)
        self.result_view.place(relx=.5, y=top, relwidth=.5, relheight=1,
                               x=4, width=-4, height=-top)
        self.paint()
        self.root.after_idle(self.refresh_result_preview)

    def generate(self,video,sketch_guided=False):
        if self.busy or self.video_dialog_open:
            return
        self.lift()
        if self.paper.is_empty():
            self.status.configure(text='Draw something first.')
            return
        if not self.subject.get().strip():
            self.awaiting_suggestions = True
            if self.guesses:
                self.status.configure(text='Hold over a suggestion on the live bar, or select it on the right.')
            else:
                self.pending_generation = (self.revision, video, sketch_guided)
                self.identify()
            return
        subject = self.subject.get().strip()
        if not subject:
            return
        sketch = self.paper.get_sketch()
        if subject.casefold() == 'flower':
            from airdraw.generation.video_library import drawing_colors
            if video or 'yellow' in drawing_colors(sketch):
                subject = 'sunflower'
                self.subject.set(subject)
        if video:
            self.generate_video(subject, sketch)
            return
        revision = self.revision
        self.busy = True
        self.generation_started = time.monotonic()
        self.image_status.set('Creating image · please wait')
        self.status.configure(text='Creating ' + subject + '…')
        events = self.events
        def work():
            try:
                from airdraw.generation.direct_generation import generate_image
                still, credit = generate_image(subject, sketch)
                title = 'Reference photo' if credit else 'AI image'
                events.put(('still_result',(revision,subject,title,still,credit)))
            except Exception as exc:
                events.put(('error',str(exc)))
            finally:
                events.put(('done',None))
        threading.Thread(target=work, daemon=True).start()

    def generate_video(self, subject, sketch):
        """Generate image-conditioned AI motion without launching a browser."""
        if self.busy:
            return
        self.busy = True
        revision = self.revision
        self.generation_started = time.monotonic()
        still = (self.last_still[1].copy() if self.last_still and self.last_still[0] == self.revision
                 and self.last_still[2] == subject.casefold() else None)
        credit = self.last_still_credit if still is not None else ''
        self.image_status.set('Generating AI motion · Lightricks GPU…')
        self.status.configure(text='Generating AI motion · Lightricks GPU…')
        events = self.events
        def work():
            from airdraw.generation.ltx_video import generate_ai_video, VideoGenerationError
            try:
                from airdraw.generation.video_library import load_clip
                try:
                    clip = load_clip(subject, sketch)
                except (OSError, ValueError, RuntimeError):
                    clip = None
                if clip is not None:
                    events.put(('video_result', (revision, subject, clip)))
                    return
                from airdraw.generation.direct_generation import generate_image
                try:
                    image, attribution = (still, credit) if still is not None else generate_image(subject, sketch)
                except RuntimeError:
                    # Keep the drawing as the visual reference if the separate
                    # image service is unavailable.
                    try:
                        data, frames, fps = generate_ai_video(sketch, subject, timeout=150, provider='sketch')
                        title = 'AI video · LTX drawing-guided'
                    except VideoGenerationError:
                        events.put(('video_progress', 'Trying Lightricks LTX-2.3 GPU…'))
                        data, frames, fps = generate_ai_video(sketch, subject, timeout=180, provider='sketch23')
                        title = 'AI video · LTX-2.3 drawing-guided'
                    result = (title, frames, data, fps, '.mp4', '')
                    events.put(('video_result', (revision, subject, result)))
                    return
                events.put(('video_scene', (revision, subject, image, attribution)))
                events.put(('video_progress', 'Searching for matching video…'))
                from airdraw.generation.visual_footage import find_matching_video_fast
                matched = find_matching_video_fast(subject, image)
                if matched is not None:
                    events.put(('video_result', (revision, subject, matched)))
                    return
                events.put(('video_progress', 'Generating AI video…'))
                try:
                    data, frames, fps = generate_ai_video(image, subject, timeout=150)
                    title = 'AI video · LTX'
                except VideoGenerationError:
                    events.put(('video_progress', 'Trying Lightricks LTX-2.3 GPU…'))
                    data, frames, fps = generate_ai_video(image, subject, timeout=180, provider='ltx23')
                    title = 'AI video · LTX-2.3'
                result = (title, frames, data, fps, '.mp4', attribution)
                events.put(('video_result', (revision, subject, result)))
            except VideoGenerationError as exc:
                events.put(('error', 'AI video could not finish. Select Generate video to retry. ' + str(exc)))
            except Exception as exc:
                events.put(('error', 'Video generation failed: ' + str(exc)))
            finally:
                events.put(('done', None))
        threading.Thread(target=work, daemon=True).start()

    def video_options(self, subject, sketch):
        from airdraw.ui.free_footage_ui import open_free_footage
        open_free_footage(self, subject, sketch)

    def start_motion_video(self, image, prompt):
        self.status.configure(text='Paid video is disabled. Use Find free video for real footage.')

    def reverse_ai_clip(self):
        if self.busy:
            return
        if not self.gallery or self.gallery[self.index][0] not in (
                'Imported AI video', 'Color-stabilized AI video', 'Reversed AI video'):
            self.status.configure(text='Import and select an AI video first.')
            return
        data = self.gallery[self.index][2]
        self.busy = True
        self.status.configure(text='Reversing AI clip without audio…')
        events = self.events
        def work():
            try:
                from airdraw.generation.video_reversal import reverse_ai_video
                output, frames, fps = reverse_ai_video(data)
                events.put(('result', ('Reversed AI video', frames, output, fps)))
            except Exception as exc:
                events.put(('error', str(exc)))
            finally:
                events.put(('done', None))
        threading.Thread(target=work, daemon=True).start()

    def browse(self,delta):
        if self.gallery:
            self.index = (self.index+delta)%len(self.gallery)
            self.tick = 0
            self.caption.configure(text=f'{self.gallery[self.index][0]}   {self.index+1}/{len(self.gallery)}')
            if delta:
                self.show_view('result')

    def poll(self):
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == 'off':
                self.stop.set()
                self.tracking_fps = 0.0
                self.camera_snapshot = None
                self.air_frame = None
                self.lift()
                self.paint()
                self.cam.configure(text='Start hand drawing')
                if self.camera_failed and self.view == 'camera':
                    # Keep the last good frame visible during reconnection.
                    if self.last_camera_frame is None:
                        self.preview.configure(image='', text='Camera unavailable', height=1, width=1)
                    self.gesture.configure(text='Camera paused · retrying' if self.camera_retries else 'Camera paused')
                else:
                    if self.view == 'camera':
                        self.show_view('canvas')
                    self.last_camera_frame = None
                    self.preview.configure(image='',text='Camera off',height=0,width=0)
                    self.gesture.configure(text='Mouse mode')
                self.area.delete('cursor')
                if self.camera_failed and self.camera_retries > 0:
                    self.camera_retries -= 1
                    self.cam.configure(text='Stop retrying')
                    self.status.configure(text='Camera unavailable · retrying shortly')
                    def retry_camera():
                        self.camera_retry_job = None
                        self.camera()
                    self.camera_retry_job = self.root.after(7000, retry_camera)
            elif kind == 'camera_failed':
                self.camera_failed = True
                self.status.configure(text=value)
            elif kind == 'camera_info':
                width, height = value
                extra = ' · 1080p snapshot export' if self.requested_camera_mode == '1080p export' else ''
                self.status.configure(text=f'Camera active · {width} × {height} native{extra}')
            elif kind == 'gesture_action':
                if not self.stop.is_set() and not self.video_dialog_open:
                    self.lift()
                    if value == 'clear':
                        self.clear()
                    elif value in ('submit', 'submit_video'):
                        self.generate(value == 'submit_video')
            elif kind == 'error':
                self.status.configure(text=value[:105])
                self.image_status.set(value[:105])
            elif kind == 'classifier_ready':
                self.classifier = value
            elif kind == 'identify_done':
                self.identifying = False
            elif kind == 'identified':
                revision, best, confidence, guesses, auto, previous_subject = value
                if revision != self.revision:
                    self.status.configure(text='Drawing changed. Recognize it again.')
                elif not best:
                    self.status.configure(text='Recognition unavailable. Enter a subject manually.')
                else:
                    self.identify_cache = (revision, best, confidence, guesses)
                    self.guesses = guesses
                    for b, (name, probability) in zip(self.choices, guesses):
                        b.configure(text=name.title())
                    if confidence >= .75 and self.subject.get() == previous_subject:
                        self.subject.set(best)
                        self.awaiting_suggestions = False
                        self.status.configure(text='Recognition complete.')
                        pending = self.pending_generation
                        self.pending_generation = None
                        if pending and pending[0] == revision and not previous_subject.strip():
                            self.root.after(0, lambda p=pending: self.generate(p[1], p[2]))
                    else:
                        self.pending_generation = None
                        self.status.configure(text='Choose a suggestion or enter the object name.')
            elif kind == 'footage_ui':
                callback, event_kind, data = value
                if callback is getattr(self, 'footage_update', None):
                    callback(event_kind, data)
            elif kind == 'done':
                self.busy = False
                if self.generation_started is not None:
                    self.generation_started = None
                    self.image_status.set(self.status.cget('text'))
            elif kind == 'video_audit':
                self.status.configure(text=value)
            elif kind == 'scene_ready':
                revision, subject, still = value
                if revision == self.revision and subject.casefold() == self.subject.get().strip().casefold():
                    self.last_still = (revision, still, subject.casefold())
                    self.gallery.append(('Realistic scene', [still]))
                    del self.gallery[:-8]
                    self.index = -1
                    self.browse(0)
                    self.status.configure(text='Realistic scene ready.')
                    if self.scene_update:
                        self.scene_update(image=still)
            elif kind == 'scene_failed':
                self.status.configure(text='Scene generation failed: ' + value[:90])
                if self.scene_update:
                    self.scene_update(error='Scene generation failed: ' + value[:90])
            elif kind == 'still_result':
                revision, subject, title, still = value[:4]
                credit = value[4] if len(value) > 4 else ''
                if revision != self.revision or subject.casefold() != self.subject.get().strip().casefold():
                    self.status.configure(text='Drawing changed. Generate the image again.')
                    continue
                self.last_still = (revision, still, subject.casefold())
                self.last_still_credit = credit
                if credit:
                    self.gallery_credits[id(still)] = credit
                    if len(self.gallery_credits) > 16:
                        self.gallery_credits = {id(still): credit}
                self.events.put(('result', (title, [still])))
            elif kind == 'video_progress':
                self.status.configure(text=value)
            elif kind == 'video_scene':
                revision, subject, image, credit = value
                if revision == self.revision and subject.casefold() == self.subject.get().strip().casefold():
                    self.last_still = (revision, image, subject.casefold())
                    self.last_still_credit = credit
            elif kind == 'video_result':
                revision, subject, result = value
                if revision != self.revision or subject.casefold() != self.subject.get().strip().casefold():
                    self.status.configure(text='Drawing changed. Generate the video again.')
                    continue
                self.events.put(('result', result))
            elif kind == 'result':
                self.gallery.append(value)
                del self.gallery[:-8]
                self.index = -1
                self.browse(0)
                self.show_view('result')
                if self.view == 'camera':
                    self.show_image_beside_camera()
                else:
                    self.show_result_beside_drawing()
                self.refresh_result_preview()
                self.root.after_idle(self.refresh_result_preview)
                self.status.configure(text=value[0]+' ready')
                self.image_status.set(value[0]+' ready')
        # Consume stroke samples in capture order, even if the preview
        # skipped frames. Use capture timestamps for the adaptive filter.
        for _ in range(128):
            try:
                stamp, sample = self.stroke_samples.get_nowait()
            except queue.Empty:
                break
            if self.stop.is_set() or self.video_dialog_open:
                continue
            if self.last_air_draw and stamp - self.last_air_draw > .20:
                self.lift()
            self.last_air_draw = stamp
            self.air_stroke_active = True
            if self.view == 'camera':
                self.point(*self.smooth_air_point(sample, stamp))
            elif self.air_enabled.get():
                self.handle_air_point(*sample)
            else:
                self.point(*self.smooth_air_point(sample, stamp))
        if self.air_stroke_active and time.monotonic() - self.last_air_draw > .20:
            self.lift()
        if not self.frames.empty():
            frame,name,action,point,air = self.frames.get_nowait()
            if not self.stop.is_set():
                self.air_frame = air
                if time.monotonic()-self.last_preview > .06:
                    self.last_camera_frame = frame
                    self.render_camera_preview()
                    self.last_preview = time.monotonic()
                gesture_name = (name or 'No hand').replace('_',' ').title()
                self.gesture.configure(text=f'{gesture_name} · {self.tracking_fps:.0f} FPS')
                if self.video_dialog_open:
                    self.reset_air_hover()
                    self.lift()
                if (self.view == 'canvas' and self.air_enabled.get() and
                        not self.drawing and time.monotonic()-self.last_air_paint > .10):
                    self.paint()
                self.refresh_camera_toolbar()
                self.area.delete('cursor')
                if point and self.view == 'canvas':
                    x,y,n = point
                    u,v = self.x+x*self.side/n,self.y+y*self.side/n
                    self.area.create_oval(u-7,v-7,u+7,v+7,outline=ACCENT,width=3,tags='cursor')
        if self.gallery:
            frames = self.gallery[self.index][1]
            if self.tick%3==0 and (len(frames)>1 or self.tick%30==0):
                fps = self.gallery[self.index][3] if len(self.gallery[self.index]) > 3 else 1000/60
                frame_index = int(self.tick * .02 * fps) % len(frames)
                frame = frames[frame_index]
                popup = getattr(self, 'result_popup', None)
                if popup is not None and popup.winfo_exists():
                    show(self.result_popup_label, frame)
                if self.view == 'result' or self.result_view.winfo_manager():
                    key = (self.index, frame_index, self.full_result.winfo_width(),
                           self.full_result.winfo_height())
                    if key != getattr(self, 'last_render', None):
                        show(self.full_result, frame)
                        self.last_render = key
            self.tick += 1
        if self.generation_started is not None:
            elapsed = int(time.monotonic() - self.generation_started)
            self.image_status.set(f'Generating · {elapsed}s')
        self.poll_job = self.root.after(20,self.poll)

    def save_camera_frame(self):
        frame = self.camera_snapshot
        if frame is None or self.stop.is_set():
            self.status.configure(text='Start hand drawing to capture a camera frame.')
            return
        mode = self.camera_mode.get()
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension='.png',
                                            filetypes=[('PNG image', '*.png')])
        if not path:
            return
        try:
            from airdraw.gesture.camera_capture import export_camera_frame
            output = export_camera_frame(frame, mode)
            ok, encoded = cv2.imencode('.png', output)
            if not ok:
                raise ValueError('Could not encode the camera frame.')
            from airdraw.generation.safe_output import write_bytes_atomic
            write_bytes_atomic(path, encoded.tobytes())
            h, w = output.shape[:2]
            self.status.configure(text=f'Saved camera frame · {w} × {h}')
        except (ValueError, OSError, cv2.error) as exc:
            messagebox.showerror('Camera export failed', str(exc), parent=self.root)

    def save(self,result=False):
        self.lift()
        if result and not self.gallery:
            self.status.configure(text='Create an image or video first.')
            return
        entry = self.gallery[self.index] if result else None
        frames = entry[1] if entry else [self.paper.get_sketch()]
        is_video = bool(entry and len(entry) > 2)
        ext = (entry[4] if len(entry) > 4 else '.mp4') if is_video else ('.gif' if len(frames)>1 else '.png')
        path = filedialog.asksaveasfilename(defaultextension=ext,filetypes=[(ext.upper(),'*'+ext)])
        if path:
            try:
                from airdraw.generation.safe_output import write_bytes_atomic
                if is_video:
                    if Path(path).suffix.lower() != ext:
                        raise ValueError('Save using the original ' + ext + ' extension.')
                    if len(entry) > 5 and entry[5] and Path(path + '.credits.txt').exists():
                        if not messagebox.askyesno('Replace credits?', 'Replace the existing credits file?', parent=self.root):
                            return
                    write_bytes_atomic(path, entry[2])
                    if len(entry) > 5 and entry[5]:
                        write_bytes_atomic(path + '.credits.txt', entry[5].encode('utf-8'))
                    self.status.configure(text='Saved '+Path(path).name)
                    return
                images = [Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)) for f in frames]
                import io
                output = io.BytesIO()
                image_format = Image.registered_extensions().get(Path(path).suffix.lower())
                if not image_format:
                    raise ValueError('Choose a supported image extension.')
                if len(images)>1:
                    images[0].save(output,format=image_format,save_all=True,append_images=images[1:],duration=60,loop=0)
                else:
                    images[0].save(output,format=image_format)
                write_bytes_atomic(path, output.getvalue())
                credit = self.gallery_credits.get(id(frames[0])) if result else ''
                if credit:
                    write_bytes_atomic(path + '.credits.txt', credit.encode('utf-8'))
                self.status.configure(text='Saved '+Path(path).name)
            except (OSError,ValueError) as exc:
                messagebox.showerror('Save failed',str(exc))

    def close(self):
        self.stop.set()
        for job in (getattr(self, 'poll_job', None), self.auto_job, self.paint_job, self.camera_retry_job):
            if job:
                try:
                    self.root.after_cancel(job)
                except tk.TclError:
                    pass
        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=3)
        self.root.destroy()


def run(start_camera=False):
    os.chdir(ROOT)
    root = tk.Tk()
    studio = Studio(root)
    if start_camera:
        studio.camera_retries = 3
        root.after(250, studio.camera)
    root.mainloop()

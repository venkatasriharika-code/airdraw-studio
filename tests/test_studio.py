"""Offline AirDraw regression tests."""
import gc
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from airdraw.ui.canvas import SketchCanvas
from airdraw.ui.demo_sketches import make_sample, animate
from airdraw.gesture.gesture_machine import GestureStateMachine


class CanvasTests(unittest.TestCase):
    def test_samples_and_animation(self):
        for name in ('Sunflower', 'Airplane', 'House'):
            image = make_sample(name, 256)
            self.assertEqual(image.shape, (256, 256, 3))
            self.assertTrue(np.any(image < 245))
        frames = animate(image, count=4, size=128)
        self.assertEqual(len(frames), 4)
        self.assertEqual(frames[0].shape, (128, 128, 3))
        self.assertFalse(np.array_equal(frames[0], frames[2]))

    def test_stroke_fill_clear(self):
        canvas = SketchCanvas(128, 128)
        self.assertTrue(canvas.is_empty())
        canvas.set_color((0, 0, 255))
        canvas.add_point((10, 10), 128, 128)
        canvas.add_point((90, 90), 128, 128)
        canvas.pen_up()
        self.assertFalse(canvas.is_empty())
        canvas.flood_fill((120, 10), 128, 128, (0, 255, 0))
        self.assertEqual(tuple(canvas.canvas[10, 120]), (0, 255, 0))
        canvas.clear()
        self.assertTrue(canvas.is_empty())


class GestureTests(unittest.TestCase):
    def test_submit_and_clear_only_once_per_hold(self):
        machine = GestureStateMachine(fist_hold_time=1)
        points = [(0, 0)] * 21
        self.assertEqual(machine.update(points, 'ROCK'), 'submit')
        self.assertIsNone(machine.update(points, 'ROCK'))
        machine.update(None)
        self.assertEqual(machine.update(points, 'ROCK'), 'submit')
        with patch('airdraw.gesture.gesture_machine.time.time', side_effect=[10, 12, 15, 16]):
            self.assertIsNone(machine.update(points, 'FIST'))
            self.assertEqual(machine.update(points, 'FIST'), 'clear')
            self.assertIsNone(machine.update(points, 'FIST'))
            self.assertIsNone(machine.update(points, 'PALM'))


class StudioTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from airdraw.studio import Studio
        self.root = tk.Tk()
        self.root.withdraw()
        self.studio = Studio(self.root)
        self.clip_patch = patch('airdraw.generation.video_library.load_clip', return_value=None)
        self.clip_patch.start()
        self.search_patch = patch('airdraw.generation.visual_footage.find_matching_video', return_value=None)
        self.search_patch.start()
        self.root.update()

    def tearDown(self):
        deadline = time.monotonic() + 15
        while (self.studio.identifying or self.studio.busy) and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.02)
        self.studio.close()
        if self.clip_patch is not None:
            self.clip_patch.stop()
        self.search_patch.stop()
        self.studio = self.root = None
        gc.collect()

    def wait_until(self, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if predicate():
                return
            time.sleep(.02)
        self.fail('Timed out waiting for Studio')

    def close_dialog(self):
        for child in self.root.winfo_children():
            if child.winfo_class() == 'Toplevel':
                child.tk.call(child.protocol('WM_DELETE_WINDOW'))

    def test_sample_undo_redo_and_local_animation(self):
        s = self.studio
        s.load_sample('House')
        self.assertEqual(s.subject.get(), 'house')
        s.restore(s.history, s.redo)
        self.assertTrue(s.paper.is_empty())
        s.restore(s.redo, s.history)
        self.assertFalse(s.paper.is_empty())
        s.animate_sketch()
        self.wait_until(lambda: bool(s.gallery))
        self.assertEqual(s.gallery[-1][0], 'Local sketch animation')
        self.assertEqual(s.view, 'result')
        s.show_view('canvas')
        self.assertEqual(s.view, 'canvas')

    def test_image_video_pipeline_and_failure(self):
        with patch('airdraw.generation.direct_generation.generate_image', side_effect=lambda subject, sketch: (sketch.copy(), '')):
            self.studio.load_sample('Airplane')
            self.studio.generate(False)
            self.wait_until(lambda: not self.studio.busy)
        self.assertEqual(len(self.studio.gallery), 1)
        self.assertEqual(self.studio.last_still[0], self.studio.revision)
        with patch('airdraw.generation.direct_generation.generate_image', side_effect=RuntimeError('Network unavailable')):
            self.studio.generate(False)
            self.wait_until(lambda: not self.studio.busy)
        self.assertIn('Network unavailable', self.studio.status.cget('text'))

    def test_stale_image_is_not_shown_after_sketch_changes(self):
        s = self.studio
        s.load_sample('House')
        revision = s.revision
        image = s.paper.get_sketch()
        s.load_sample('Airplane')
        s.events.put(('still_result', (revision, 'house', 'AI image', image)))
        self.wait_until(lambda: s.events.empty())
        self.assertFalse(s.gallery)
        self.assertIsNone(s.last_still)
        self.assertIn('changed', s.status.cget('text'))

    def test_generate_video_keeps_video_in_studio(self):
        s = self.studio
        s.load_sample('House')
        image = s.paper.get_sketch()
        s.last_still = (s.revision, image, 'house')
        with patch('airdraw.generation.ltx_video.generate_ai_video', return_value=(b'video', [image, image], 24)) as render, \
             patch('webbrowser.open') as browser:
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        self.assertEqual(render.call_args.args[1], 'house')
        browser.assert_not_called()
        self.assertEqual(s.gallery[-1][0], 'AI video · LTX')
        self.assertFalse(s.video_dialog_open)

    @unittest.skipUnless((ROOT / 'assets/videos/library.json').exists(), 'Optional local media is not installed')
    def test_prepared_video_plays_without_gpu(self):
        self.clip_patch.stop()
        self.clip_patch = None
        s = self.studio
        s.load_sample('Computer')
        with patch('airdraw.generation.ltx_video.generate_ai_video') as gpu:
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        gpu.assert_not_called()
        self.assertEqual(s.gallery[-1][0], 'Video · Computer')
        self.assertGreater(len(s.gallery[-1][1]), 1)

    def test_flower_recognition_uses_sunflower_video(self):
        self.clip_patch.stop()
        self.clip_patch = None
        s = self.studio
        s.load_sample('Sunflower')
        s.subject.set('flower')
        with patch('airdraw.generation.ltx_video.generate_ai_video') as gpu:
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        gpu.assert_not_called()
        self.assertEqual(s.gallery[-1][0], 'Video · Sunflower')

    def test_fill_keeps_selected_color_and_tool(self):
        s = self.studio
        s.select('Fill')
        s.color('#ff5366')
        s.point(50, 50, 100)
        s.lift()
        self.assertEqual(s.tool, 'Fill')
        self.assertEqual(tuple(s.paper.canvas[512, 512]), (102, 83, 255))

    def test_drawing_window_opens(self):
        self.studio.open_drawing_window()
        self.root.update()
        self.assertTrue(self.studio.drawing_popup.winfo_exists())

    def test_generate_video_creates_scene_if_needed(self):
        s = self.studio
        s.load_sample('Airplane')
        image = s.paper.get_sketch()
        with patch('airdraw.generation.direct_generation.generate_image', return_value=(image, '')) as generate, \
             patch('airdraw.generation.ltx_video.generate_ai_video', return_value=(b'video', [image, image], 24)) as render, \
             patch('webbrowser.open') as browser:
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        generate.assert_called_once()
        self.assertEqual(render.call_args.args[1], 'airplane')
        browser.assert_not_called()

    def test_video_gpu_failure_reports_error_without_fake_video(self):
        from airdraw.generation.ltx_video import VideoGenerationError
        s = self.studio
        s.load_sample('House')
        image = s.paper.get_sketch()
        s.last_still = (s.revision, image, 'house')
        with patch('airdraw.generation.ltx_video.generate_ai_video', side_effect=VideoGenerationError('quota')), \
             patch('airdraw.generation.photo_motion.render_motion') as preview, \
             patch('webbrowser.open') as browser:
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        self.assertFalse(s.gallery)
        self.assertIn('retry', s.status.cget('text'))
        preview.assert_not_called()
        browser.assert_not_called()

    def test_video_tries_second_lightricks_model(self):
        from airdraw.generation.ltx_video import VideoGenerationError
        s = self.studio
        s.load_sample('House')
        image = s.paper.get_sketch()
        s.last_still = (s.revision, image, 'house')
        with patch('airdraw.generation.ltx_video.generate_ai_video',
                   side_effect=[VideoGenerationError('busy'), (b'video', [image], 24)]) as generate:
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        self.assertEqual(generate.call_args.kwargs['provider'], 'ltx23')
        self.assertEqual(s.gallery[-1][0], 'AI video · LTX-2.3')

    def test_video_can_use_drawing_when_image_service_fails(self):
        s = self.studio
        s.load_sample('House')
        image = s.paper.get_sketch()
        with patch('airdraw.generation.direct_generation.generate_image', side_effect=RuntimeError('offline')), \
             patch('airdraw.generation.ltx_video.generate_ai_video', return_value=(b'video', [image], 24)) as generate:
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        self.assertEqual(generate.call_args.kwargs['provider'], 'sketch')
        self.assertIn('drawing-guided', s.gallery[-1][0])

    def test_auto_identification_preserves_manual_subject(self):
        s = self.studio
        s.classifier = types.SimpleNamespace(classify=lambda image: ('flower', .9), top_predictions=[('flower', .9)])
        s.point(20, 20, 100)
        s.lift()
        self.wait_until(lambda: bool(s.guesses))
        self.assertEqual(s.subject.get(), 'flower')
        s.subject.set('my sunflower')
        s.events.put(('identified', (s.revision, 'flower', .9, [('flower', .9)], True, '')))
        self.wait_until(lambda: s.events.empty())
        self.assertEqual(s.subject.get(), 'my sunflower')

    def test_identification_reuses_result_until_sketch_changes(self):
        s = self.studio
        calls = []
        def classify(image):
            calls.append(1)
            return 'house', .9
        s.classifier = types.SimpleNamespace(classify=classify, top_predictions=[('house', .9)])
        s.load_sample('House')
        s.identify()
        self.wait_until(lambda: not s.identifying and bool(s.guesses))
        s.identify()
        self.wait_until(lambda: s.events.empty())
        self.assertEqual(len(calls), 1)
        s.changed()
        s.identify()
        self.wait_until(lambda: not s.identifying)
        self.assertEqual(len(calls), 2)

    def test_camera_view_keeps_hand_drawing_active(self):
        s = self.studio
        s.stop.clear()
        s.last_camera_frame = np.full((720, 1280, 3), 100, np.uint8)
        s.show_view('camera')
        self.root.update()
        self.assertEqual(s.camera_panel.winfo_manager(), 'pack')
        self.assertEqual(s.area.winfo_manager(), '')
        s.handle_air_point(50, 50, 100)
        self.assertEqual(s.view, 'camera')
        self.assertTrue(s.drawing)
        s.lift()
        s.show_view('canvas')
        self.assertEqual(s.view, 'camera')
        s.stop.set()

    def test_clear_keeps_live_camera_visible(self):
        s = self.studio
        s.load_sample('House')
        s.stop.clear()
        frame = np.full((480, 640, 3), 100, np.uint8)
        s.last_camera_frame = frame
        s.show_view('camera')
        self.root.update()
        s.clear()
        self.root.update()
        self.assertEqual(s.view, 'camera')
        self.assertEqual(s.camera_panel.winfo_manager(), 'pack')
        self.assertIs(s.last_camera_frame, frame)
        self.assertTrue(s.paper.is_empty())
        s.stop.set()

    def test_result_popup_keeps_live_camera_visible(self):
        s = self.studio
        s.load_sample('House')
        s.events.put(('result', ('Test image', [s.paper.get_sketch()])))
        self.wait_until(lambda: bool(s.gallery))
        s.stop.clear()
        s.show_view('camera')
        s.open_result_window()
        self.root.update()
        self.assertEqual(s.view, 'camera')
        self.assertTrue(s.result_popup.winfo_exists())
        s.result_popup.tk.call(s.result_popup.protocol('WM_DELETE_WINDOW'))
        s.stop.set()

    def test_generated_image_preview_has_visible_space_with_camera(self):
        s = self.studio
        self.root.deiconify()
        self.root.geometry('1180x760')
        self.root.update()
        s.load_sample('Airplane')
        s.stop.clear()
        s.show_view('camera')
        image = s.paper.get_sketch()
        s.events.put(('still_result', (s.revision, 'airplane', 'AI image', image, '')))
        self.wait_until(lambda: bool(s.gallery))
        self.root.update()
        self.assertGreaterEqual(s.full_result.winfo_height(), 120)
        self.assertGreaterEqual(s.full_result.winfo_width(), 150)
        self.assertTrue(s.full_result.winfo_ismapped())
        self.assertTrue(hasattr(s.full_result, 'photo'))
        self.assertFalse(s.result.winfo_ismapped())
        self.assertEqual(s.view, 'camera')
        s.stop.set()

    def test_air_filter_resets_when_pen_lifts(self):
        s = self.studio
        first = s.smooth_air_point((10, 10, 100))
        s.smooth_air_point((90, 90, 100))
        s.lift()
        self.assertEqual(s.smooth_air_point((10, 10, 100)), first)

    def test_video_uses_current_subject(self):
        s = self.studio
        s.load_sample('Airplane')
        s.subject.set('helicopter')
        image = s.paper.get_sketch()
        with patch('airdraw.generation.direct_generation.generate_image', return_value=(image, '')) as generate, \
             patch('airdraw.generation.ltx_video.generate_ai_video', return_value=(b'video', [image, image], 24)):
            s.generate(True)
            self.wait_until(lambda: not s.busy)
        self.assertEqual(generate.call_args.args[0], 'helicopter')

    def test_hand_toolbar_dwell_selects_color_and_subject(self):
        s = self.studio
        s.handle_air_point(50, 5, 100)
        s.air_hover_since -= 1
        s.handle_air_point(50, 5, 100)
        s.reset_air_hover()
        s.guesses = [('bird', .9)]
        s.awaiting_suggestions = True
        s.handle_air_point(50, 5, 100)
        s.air_hover_since -= 1
        s.handle_air_point(50, 5, 100)
        self.assertEqual(s.subject.get(), 'bird')
        self.assertFalse(s.awaiting_suggestions)

    def test_real_checkpoint_inference(self):
        s = self.studio
        s.load_sample('House')
        s.identify()
        self.wait_until(lambda: not s.identifying and bool(s.guesses), timeout=90)
        self.assertTrue(len(s.guesses) >= 1)

    def test_stabilized_video_can_be_reversed(self):
        frame = np.zeros((32, 32, 3), np.uint8)
        self.studio.gallery = [('Color-stabilized AI video', [frame, frame], b'video', 24)]
        with patch('airdraw.generation.video_reversal.reverse_ai_video', return_value=(b'reversed', [frame, frame], 24)) as reverse:
            self.studio.reverse_ai_clip()
            self.wait_until(lambda: not self.studio.busy)
        reverse.assert_called_once_with(b'video')
        self.assertEqual(self.studio.gallery[-1][0], 'Reversed AI video')

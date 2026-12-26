"""
hand_tracker.py
Wraps MediaPipe's newer Tasks API (HandLandmarker) instead of the legacy
mp.solutions API, which has a known packaging bug in recent pip releases
(mp.solutions missing entirely on many Windows/Python setups as of 2026).
The Tasks API downloads its own model file on first run and doesn't
depend on mp.solutions at all.
"""
from airdraw.paths import PROJECT_ROOT
import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import time

MODEL_PATH = os.path.join(str(PROJECT_ROOT / "models"), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Standard 21-point hand skeleton connections, used only for drawing the overlay.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (17, 18), (18, 19), (19, 20),# pinky
    (0, 17),                               # palm base
]


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.5, tracking_conf=0.5):
        if not os.path.exists(MODEL_PATH):
            print("Downloading hand landmark model (first run only)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
            running_mode=mp_vision.RunningMode.VIDEO,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(options)
        self._start_time = time.monotonic()
        self._last_timestamp_ms = -1

    def process(self, frame_rgb, timestamp_ms=None):
        """Run detection on an RGB video frame, return raw Tasks-API result."""
        if timestamp_ms is None:
            timestamp_ms = int((time.monotonic() - self._start_time) * 1000)
        # MediaPipe VIDEO mode requires strictly increasing timestamps, even
        # when two frames are processed within the same millisecond.
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        return self.detector.detect_for_video(mp_image, timestamp_ms)

    def close(self):
        """Release the MediaPipe task resources; safe to call more than once."""
        detector = getattr(self, "detector", None)
        if detector is not None:
            self.detector = None
            detector.close()

    def get_landmarks(self, results, frame_shape):
        """Convert normalized landmarks to pixel coordinates for each hand found."""
        if results is None or not getattr(results, "hand_landmarks", None):
            return []
        h, w = frame_shape[:2]
        landmarks_list = []
        for hand_landmarks in results.hand_landmarks:
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
            landmarks_list.append(points)
        return landmarks_list

    def draw_landmarks(self, frame, results):
        """Draw a visible violet marker on every fingertip."""
        if results is None or not getattr(results, "hand_landmarks", None):
            return frame
        h, w = frame.shape[:2]
        for hand_landmarks in results.hand_landmarks:
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
            if len(points) < 21:
                continue
            violet = (250, 139, 167)
            dark = (61, 37, 65)
            fingers = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8),
                       (0, 9, 10, 11, 12), (0, 13, 14, 15, 16),
                       (0, 17, 18, 19, 20))
            edges = [(a, b) for finger in fingers for a, b in zip(finger, finger[1:])]
            for a, b in edges:
                cv2.line(frame, points[a], points[b], dark, 4, cv2.LINE_AA)
            for a, b in edges:
                cv2.line(frame, points[a], points[b], violet, 2, cv2.LINE_AA)
            for p in points:
                cv2.circle(frame, p, 3, dark, -1, cv2.LINE_AA)
                cv2.circle(frame, p, 2, violet, -1, cv2.LINE_AA)
            for tip in (4, 8, 12, 16, 20):
                cv2.circle(frame, points[tip], 8, dark, 3, cv2.LINE_AA)
                cv2.circle(frame, points[tip], 7, violet, 2, cv2.LINE_AA)
                cv2.circle(frame, points[tip], 2, (255, 255, 255), -1, cv2.LINE_AA)
        return frame

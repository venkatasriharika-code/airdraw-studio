"""
main.py
Run this locally (CPU is fine). Draw directly on your live webcam feed
by pointing with your index finger. A two-row toolbar at the top lets
you pick preset colors, a custom color from a rainbow strip, the fill
bucket, or the eraser -- just point at it to select.

Controls:
  Point, below the toolbar        -> draw / erase / fill (per selected tool)
  Point, in the toolbar           -> select that tool / color
  Open palm                       -> lift pen
  Rock on (index + pinky)         -> submit sketch for AI image
  Thumbs up                       -> submit sketch for AI video
  Fist, held ~1s                  -> clear canvas
  s                                -> toggle fullscreen
  q                                -> quit
"""
import threading
import cv2
import numpy as np

from airdraw.gesture.hand_tracker import HandTracker
from airdraw.gesture.gesture_machine import GestureStateMachine
from airdraw.ui.canvas import SketchCanvas
from airdraw.generation.free_ai_client import FreeAIClient
from airdraw.gesture.ml_gesture_classifier import MLGestureClassifier
from airdraw.recognition.sketch_classifier import SketchClassifier

# Default prompt for AI generation (can be overridden)
PROMPT = ""

# Set to True only after you've actually run collect_gesture_data.py and
# train_gesture_model.py. If the checkpoint doesn't exist, this falls back
# to the rule-based gesture_machine.py automatically -- no fabricated results.
USE_ML_GESTURES = True
ML_CHECKPOINT = "models/checkpoints/gesture_model_final.pth"

ROW1_HEIGHT = 72      # preset colors + eraser + fill (big enough to tap)
ROW2_HEIGHT = 56      # custom color rainbow strip
TOOLBAR_HEIGHT = ROW1_HEIGHT + ROW2_HEIGHT

# Row 1 tools, left to right: ("label", type, color_or_None)
# type is one of: "color", "erase", "fill"
ROW1_TOOLS = [
    ("Black",   "color", (18, 18, 18)),
    ("Red",     "color", (40, 40, 230)),
    ("Green",   "color", (60, 190, 60)),
    ("Blue",    "color", (220, 110, 30)),
    ("Yellow",  "color", (40, 210, 245)),
    ("Purple",  "color", (200, 70, 200)),
    ("Eraser",  "erase", None),
    ("Fill",    "fill",  None),
]

PERSON_CATEGORIES = {
    "face", "angel", "beard", "eye", "eyeglasses", "goatee", "hand",
    "mouth", "nose", "ear", "finger", "elbow", "foot", "arm", "leg",
    "head", "hair", "neck", "tooth", "smile", "mustache", "person",
    "woman", "man", "girl", "boy", "baby", "body",
}

MIN_SKETCH_CONFIDENCE = 0.25


def make_rainbow_strip(width, height):
    """Precompute a full-hue-spectrum gradient strip (BGR) for custom color picking."""
    hue = np.linspace(0, 179, width, dtype=np.uint8).reshape(1, width)
    hsv = np.zeros((1, width, 3), dtype=np.uint8)
    hsv[:, :, 0] = hue
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = 255
    bgr_row = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.repeat(bgr_row, height, axis=0)


def draw_toolbar(frame, selected_row1_idx, rainbow_strip, current_color, generating):
    w = frame.shape[1]
    n = len(ROW1_TOOLS)
    slot_w = w // n

    # Row 1 background
    cv2.rectangle(frame, (0, 0), (w, ROW1_HEIGHT), (22, 24, 32), -1)
    # Separator line
    cv2.line(frame, (0, ROW1_HEIGHT - 1), (w, ROW1_HEIGHT - 1), (80, 80, 95), 1)

    for i, (label, kind, color) in enumerate(ROW1_TOOLS):
        cx = i * slot_w + slot_w // 2
        cy = ROW1_HEIGHT // 2
        r = min(22, slot_w // 4 + 6)

        if kind == "erase":
            cv2.circle(frame, (cx, cy), r + 1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(frame, (cx - r + 4, cy - r + 5), (cx + r - 5, cy + r - 4), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(frame, (cx - r + 4, cy + r - 5), (cx + r - 5, cy - r + 5), (255, 255, 255), 2, cv2.LINE_AA)
            label_color = (220, 220, 220)
        elif kind == "fill":
            # paint bucket: tilted body + drip
            body_tl = (cx - r + 2, cy - r + 4)
            body_br = (cx + r - 8, cy + r - 6)
            cv2.rectangle(frame, body_tl, body_br, (245, 245, 245), -1, cv2.LINE_AA)
            cv2.rectangle(frame, body_tl, body_br, (120, 120, 130), 1, cv2.LINE_AA)
            cv2.circle(frame, (cx + r - 2, cy + r - 1), 4, (20, 150, 255), -1, cv2.LINE_AA)
            label_color = (220, 220, 220)
        else:
            cv2.circle(frame, (cx, cy), r, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), r, (255, 255, 255), 1, cv2.LINE_AA)
            label_color = (230, 230, 230)

        if i == selected_row1_idx:
            cv2.circle(frame, (cx, cy), r + 5, (0, 220, 240), 2, cv2.LINE_AA)

        cv2.putText(frame, label, (cx - slot_w // 2 + 6, ROW1_HEIGHT - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1, cv2.LINE_AA)

    # Row 2: custom color rainbow strip
    y0 = ROW1_HEIGHT
    frame[y0:y0 + ROW2_HEIGHT, 0:w] = rainbow_strip
    cv2.rectangle(frame, (0, y0), (w - 1, y0 + ROW2_HEIGHT - 1), (120, 120, 130), 1)
    cv2.putText(frame, "Custom color -> pick anywhere here", (10, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "Custom color -> pick anywhere here", (10, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    # Current color swatch, top-right
    swx, swy, swr = w - 34, ROW1_HEIGHT // 2, 14
    cv2.circle(frame, (swx, swy), swr, current_color, -1, cv2.LINE_AA)
    cv2.circle(frame, (swx, swy), swr, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Color", (swx - 18, swy + swr + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

    if generating:
        # pulsing banner across the top of row 1
        overlay = frame[:ROW1_HEIGHT, :].copy()
        overlay[:] = (30, 140, 255)
        cv2.addWeighted(overlay, 0.25, frame[:ROW1_HEIGHT, :], 0.75, 0, frame[:ROW1_HEIGHT, :])
        cv2.putText(frame, "Generating... (please wait)", (w // 2 - 150, ROW1_HEIGHT // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    return frame


def row1_index_at(x, frame_w):
    n = len(ROW1_TOOLS)
    slot_w = frame_w // n
    idx = x // slot_w
    return max(0, min(n - 1, idx))


def main():
    tracker = HandTracker()
    gestures = GestureStateMachine()
    canvas = SketchCanvas()
    client = FreeAIClient()
    sketch_classifier = SketchClassifier()

    ml_classifier = None
    if USE_ML_GESTURES:
        import os
        if os.path.exists(ML_CHECKPOINT):
            ml_classifier = MLGestureClassifier(model_path=ML_CHECKPOINT, confidence_threshold=0.6)
            print(f"Loaded trained gesture model from {ML_CHECKPOINT}")
        else:
            print(f"No trained model at {ML_CHECKPOINT} -- using rule-based gestures. "
                  f"Run collect_gesture_data.py then train_gesture_model.py to enable ML gestures.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        tracker.close()
        raise RuntimeError("Could not open webcam (camera index 0). Check camera access and that it is not in use.")
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "AirDraw -> AI Art"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    is_fullscreen = False

    generating = False
    generated_image = None
    last_prompt = ""
    last_classification = ""
    last_candidates = []
    selected_category_override = None
    video_frames = []
    video_frame_idx = 0

    selected_row1_idx = 0
    active_tool_kind = "color"
    canvas.set_color(ROW1_TOOLS[0][2])
    rainbow_strip = None

    def build_prompt(sketch):
        """SUBJECT-AUTHORITY prompt builder.

        Use a recognized category only when the classifier is confident enough.
        Low-confidence guesses should not override the user's actual sketch.
        """
        nonlocal last_classification, last_candidates
        if PROMPT:
            return PROMPT
        category, conf = sketch_classifier.classify(sketch)
        last_candidates = list(sketch_classifier.top_predictions[:3])
        if selected_category_override:
            category, conf = next(
                (item for item in last_candidates if item[0] == selected_category_override),
                (selected_category_override, conf),
            )
        is_person = category and category.lower() in PERSON_CATEGORIES
        user_confirmed = selected_category_override is not None
        ok_cat = bool(
            category and category != "unknown"
            and (user_confirmed or conf >= MIN_SKETCH_CONFIDENCE)
        )

        if category and category != "unknown":
            print(f"[main] Subject lock: {category} (conf={conf:.0%})")
            marker = "" if ok_cat else "? "
            last_classification = f"{marker}{category} {conf:.0%}"
        else:
            last_classification = "unknown"

        subject = f"a {category}" if ok_cat else "the exact shapes shown in the sketch"
        fidelity = (
            "Faithfully recreate this exact hand-drawn sketch: keep the same "
            "subject, pose, orientation, number of petals/parts, proportions, "
            "composition and layout. Match what is actually drawn. Do NOT "
            "invent extra details, background scenes, or characters."
        )
        if ok_cat and not is_person:
            negative_block = (
                " Do NOT generate any people, women, men, faces, portraits, "
                "humans, characters, or persons. Only the subject described."
            )
        elif not ok_cat:
            negative_block = (
                " Do NOT generate any people, women, men, faces, portraits, "
                "humans, characters, or persons. Only draw what is in the sketch."
            )
        else:
            negative_block = ""

        return (
            f"High-quality digital illustration of {subject}. "
            f"{fidelity} Professional coloring, clean art style, studio "
            f"lighting, 4k.{negative_block}"
        )

    def run_generation(sketch):
        nonlocal generating, generated_image, last_prompt, video_frames
        generating = True
        try:
            prompt = build_prompt(sketch)
            print(f"[main] prompt={prompt[:120]}...")
            image, prompt_used = client.generate(sketch, prompt)
            generated_image = image
            last_prompt = prompt_used or ""
            video_frames = []
            if image is None:
                print("[main] Image generation returned null")
        finally:
            generating = False

    def run_video_generation(sketch):
        nonlocal generating, video_frames, last_prompt, generated_image
        generating = True
        try:
            subject_prompt = build_prompt(sketch)
            scene_prompt = subject_prompt + ". Photorealistic scene, preserving the sketch design and colors."
            still_image, info = client.generate(sketch, scene_prompt)
            if still_image is None or 'coloured-sketch fallback' in (info or ''):
                print("[main] A realistic scene is required for video.")
                return
            generated_image = still_image
            last_prompt = info or ""
            motion = subject_prompt + ". The subject moves naturally through its environment. Realistic motion, stable camera."
            video_frames, _ = client.generate_video(sketch, motion, still_bgr=still_image)
            video_frames = video_frames or []
        except Exception as exc:
            print(f"[main] Video generation failed: {exc}")
        finally:
            generating = False


    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[main] Webcam stopped returning frames; closing AirDraw.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if rainbow_strip is None:
                rainbow_strip = make_rainbow_strip(w, ROW2_HEIGHT)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = tracker.process(rgb)
            hands = tracker.get_landmarks(results, frame.shape)

            ml_label, ml_conf = (None, 0.0)
            if hands:
                fx, fy = hands[0][8]

                if ml_classifier is not None:
                    ml_label, ml_conf = ml_classifier.predict(hands[0])

                if ml_label and ml_label != "NONE":
                    action = gestures.update(hands[0], gesture=ml_label)
                else:
                    action = gestures.update(hands[0])

                if isinstance(action, tuple) and action[0] == "draw_point":
                    if fy < ROW1_HEIGHT:
                        selected_row1_idx = row1_index_at(fx, w)
                        label, kind, color = ROW1_TOOLS[selected_row1_idx]
                        active_tool_kind = kind
                        if kind == "color":
                            canvas.set_color(color)
                        canvas.pen_up()
                    elif fy < TOOLBAR_HEIGHT:
                        hue = int(fx / w * 179)
                        hsv_pixel = np.uint8([[[hue, 255, 255]]])
                        bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
                        picked_color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
                        canvas.set_color(picked_color)
                        active_tool_kind = "color"
                        selected_row1_idx = -1
                        canvas.pen_up()
                    else:
                        selected_category_override = None
                        last_candidates = []
                        if active_tool_kind == "erase":
                            canvas.erase((fx, fy), w, h)
                        elif active_tool_kind == "fill":
                            canvas.flood_fill((fx, fy), w, h, canvas.current_color)
                        else:
                            canvas.add_point((fx, fy), w, h)
                elif action == "pen_up":
                    canvas.pen_up()
                elif action == "clear":
                    canvas.clear()
                    generated_image = None
                    video_frames = []
                    last_prompt = ""
                    last_classification = ""
                    last_candidates = []
                    selected_category_override = None
                elif action == "submit" and not generating:
                    canvas.pen_up()
                    if canvas.mask.max() < 10:
                        last_prompt = "Nothing drawn yet — sketch first, then rock-on"
                    else:
                        sketch = canvas.get_sketch()
                        threading.Thread(target=run_generation, args=(sketch,), daemon=True).start()
                elif action == "submit_video" and not generating:
                    canvas.pen_up()
                    if canvas.mask.max() < 10:
                        last_prompt = "Nothing drawn yet — sketch first, then thumbs up"
                    else:
                        sketch = canvas.get_sketch()
                        threading.Thread(target=run_video_generation, args=(sketch,), daemon=True).start()

            left_panel = canvas.get_overlay(frame)
            left_panel = tracker.draw_landmarks(left_panel, results)
            draw_toolbar(left_panel, selected_row1_idx, rainbow_strip, canvas.current_color, generating)

            right_panel = cv2.resize(canvas.get_sketch(), (w, h))
            # Right panel header bar
            cv2.rectangle(right_panel, (0, 0), (w, 36), (22, 24, 32), -1)
            if video_frames and not generating:
                video_frame_idx = (video_frame_idx + 1) % len(video_frames)
                right_panel = cv2.resize(video_frames[video_frame_idx], (w, h))
                cv2.rectangle(right_panel, (0, 0), (w, 36), (22, 24, 32), -1)
                cv2.putText(right_panel, "AI Animation (local)", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 220, 120), 2, cv2.LINE_AA)
            elif generated_image is not None and not generating:
                right_panel = cv2.resize(generated_image, (w, h))
                cv2.rectangle(right_panel, (0, 0), (w, 36), (22, 24, 32), -1)
                cv2.putText(right_panel, "AI Generated", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 180, 255), 2, cv2.LINE_AA)
            elif generating:
                cv2.putText(right_panel, "Generating... please wait", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 160, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(right_panel, "Sketch Preview", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1, cv2.LINE_AA)

            combined = cv2.hconcat([left_panel, right_panel])

            # Footer / status bar
            footer_h = 48
            ch, cw = combined.shape[:2]
            cv2.rectangle(combined, (0, ch - footer_h), (cw, ch), (22, 24, 32), -1)
            cv2.line(combined, (0, ch - footer_h), (cw, ch - footer_h), (80, 80, 95), 1)

            controls = "Point: draw/select | Palm: pen up | Rock-on: AI image | Thumbs up: AI video | Fist: clear | c: classify | 1-3: choose subject | q: quit"
            cv2.putText(combined, controls, (14, ch - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (150, 220, 150), 1, cv2.LINE_AA)

            # Prompt + subject overlay on the right side
            if not generating and last_prompt:
                prompt_line = "AI: " + last_prompt[:70]
                cv2.putText(combined, prompt_line, (w + 14, ch - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 180, 80), 1, cv2.LINE_AA)
            if last_classification:
                cv2.putText(combined, f"Detected: {last_classification}", (w + 14, h - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 230), 1, cv2.LINE_AA)
            if last_candidates:
                choices = "  ".join(f"{i + 1}:{name} {confidence:.0%}" for i, (name, confidence) in enumerate(last_candidates))
                cv2.putText(combined, "Candidates: " + choices, (w + 14, h - 56),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 220, 255), 1, cv2.LINE_AA)
            if not generating and generated_image is None and not video_frames:
                cv2.putText(combined, "No AI result yet — sketch then rock-on gesture", (w + 14, ch - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 170), 1, cv2.LINE_AA)

            if ml_classifier is not None:
                gesture_source = (
                    f"ML gesture: {ml_label} ({ml_conf:.0%})"
                    if ml_label and ml_label != "NONE"
                    else "ML gesture: (buffering / low conf, using rules)"
                )
                cv2.putText(combined, gesture_source, (w + 14, h - 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

            try:
                win_x, win_y, win_w, win_h = cv2.getWindowImageRect(window_name)
                if win_w > 0 and win_h > 0:
                    combined = cv2.resize(combined, (win_w, win_h), interpolation=cv2.INTER_AREA)
            except cv2.error:
                pass

            cv2.imshow(window_name, combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                is_fullscreen = not is_fullscreen
                prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop)
            elif key == ord("c") and canvas.mask.max() >= 10:
                sketch_classifier.classify(canvas.get_sketch())
                last_candidates = list(sketch_classifier.top_predictions[:3])
                selected_category_override = None
                if last_candidates:
                    last_classification = "? " + last_candidates[0][0] + f" {last_candidates[0][1]:.0%}"
                    last_prompt = "Choose 1-3 to correct the subject, then submit"
            elif key in (ord("1"), ord("2"), ord("3")) and last_candidates:
                index = key - ord("1")
                if index < len(last_candidates):
                    selected_category_override = last_candidates[index][0]
                    last_classification = f"Selected: {selected_category_override}"

    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys
    if "--classic" in sys.argv:
        main()
    else:
        from airdraw.studio import run
        run()

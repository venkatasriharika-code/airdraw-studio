"""
collect_gesture_data.py
Collects labeled hand-landmark sequences for training the gesture LSTM.
Run this, follow the on-screen instructions, and hold each gesture
steady when it says "Recording..." until it confirms a sample was saved.
"""
import cv2
import numpy as np
from pathlib import Path
from airdraw.gesture.hand_tracker import HandTracker
from airdraw.gesture.ml_gesture_classifier import GestureDataCollector

SEQUENCE_LENGTH = 30
SAMPLES_PER_GESTURE = 60  # real, honest target -- adjust if you have more patience

GESTURES = {
    0: "POINT",
    1: "PALM",
    2: "FIST",
    3: "ROCK",
    4: "THUMBS_UP",
}

INSTRUCTIONS = {
    "POINT": "Point with index finger only",
    "PALM": "Open palm, all fingers extended",
    "FIST": "Make a closed fist",
    "ROCK": "Index and pinky up (rock on)",
    "THUMBS_UP": "Thumbs up, other fingers closed",
}


def collect_gesture_data():
    tracker = HandTracker()
    collector = GestureDataCollector(sequence_length=SEQUENCE_LENGTH)
    cap = cv2.VideoCapture(0)

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    print("=== Gesture Data Collection ===")
    print("Press SPACE to start recording a sequence, ESC to quit early.\n")

    for label, gesture_name in GESTURES.items():
        print(f"\n--- {gesture_name}: {INSTRUCTIONS[gesture_name]} ---")
        print(f"Need {SAMPLES_PER_GESTURE} samples")

        collected = 0
        is_recording = False
        sequence_buffer = []

        while collected < SAMPLES_PER_GESTURE:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = tracker.process(rgb)
            hands = tracker.get_landmarks(results, frame.shape)

            cv2.putText(frame, f"{gesture_name}  ({collected}/{SAMPLES_PER_GESTURE})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if is_recording:
                cv2.putText(frame, f"Recording... {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Press SPACE to record",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if hands:
                for (x, y) in hands[0]:
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

                if is_recording:
                    sequence_buffer.append(hands[0])
                    if len(sequence_buffer) >= SEQUENCE_LENGTH:
                        if collector.add_sequence(np.array(sequence_buffer), label):
                            collected += 1
                            print(f"  Collected {collected}/{SAMPLES_PER_GESTURE}")
                        sequence_buffer = []
                        is_recording = False

            cv2.imshow("Gesture Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                print("Stopped early by user.")
                cap.release()
                cv2.destroyAllWindows()
                return
            if key == 32 and not is_recording and hands:  # SPACE
                is_recording = True
                sequence_buffer = []

        print(f"Done: {collected} {gesture_name} samples")

    output_path = data_dir / "gesture_data.json"
    collector.save_data(str(output_path))
    print(f"\nSaved to {output_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    collect_gesture_data()

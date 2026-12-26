"""
train_gesture_model.py
Trains the GestureLSTM on data you collected with collect_gesture_data.py.
Reports REAL held-out test accuracy -- not a guess, not a placeholder.
Whatever number this prints at the end is the number you're allowed to
put in your README/resume, because it's the only one that's true.
"""
import json
import numpy as np
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split

from airdraw.gesture.ml_gesture_classifier import MLGestureClassifier, GestureLSTM


def load_data(path="data/gesture_data.json"):
    with open(path) as f:
        data = json.load(f)
    sequences = np.array(data["sequences"])  # (N, 30, 21, 2)
    labels = np.array(data["labels"])
    return sequences, labels


def preprocess_all(sequences, classifier):
    """Apply the same per-frame normalization used at inference time."""
    processed = np.zeros((sequences.shape[0], sequences.shape[1], 42))
    for i, seq in enumerate(sequences):
        for t, frame_landmarks in enumerate(seq):
            # GestureDataCollector stores each frame flattened to 42 values.
            # Inference receives 21 (x, y) points, so restore that shape before
            # applying the same wrist/scale normalization.
            points = np.asarray(frame_landmarks).reshape(21, 2)
            processed[i, t] = classifier.preprocess_landmarks(points)
    return processed


def main():
    data_path = Path("data/gesture_data.json")
    if not data_path.exists():
        print(f"No data found at {data_path}. Run collect_gesture_data.py first.")
        return

    sequences, labels = load_data(str(data_path))
    print(f"Loaded {len(sequences)} total samples across {len(set(labels))} gesture classes")

    classifier = MLGestureClassifier()  # untrained model, just used for preprocessing helper
    X = preprocess_all(sequences, classifier)
    y = labels

    # Real train/test split -- the test set is never seen during training,
    # so accuracy on it is a genuine, defensible number.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} samples | Test (held out): {len(X_test)} samples")

    classifier.train(X_train, y_train, epochs=60, batch_size=16, learning_rate=0.001)

    # Evaluate on the held-out test set -- this is the only accuracy number
    # that means anything.
    classifier.model.eval()
    device = classifier.device
    X_test_t = torch.FloatTensor(X_test).to(device)
    y_test_t = torch.LongTensor(y_test).to(device)

    with torch.no_grad():
        outputs, _ = classifier.model(X_test_t)
        _, predicted = torch.max(outputs, 1)
        correct = (predicted == y_test_t).sum().item()
        test_accuracy = 100 * correct / len(y_test)

    print(f"\n{'='*50}")
    print(f"REAL HELD-OUT TEST ACCURACY: {test_accuracy:.1f}%")
    print(f"(on {len(X_test)} samples the model never trained on)")
    print(f"{'='*50}\n")

    # Per-class breakdown, so you know exactly what's strong/weak
    gesture_names = {0: "POINT", 1: "PALM", 2: "FIST", 3: "ROCK", 4: "THUMBS_UP"}
    predicted_np = predicted.cpu().numpy()
    for cls_idx, cls_name in gesture_names.items():
        mask = y_test == cls_idx
        if mask.sum() == 0:
            continue
        cls_acc = 100 * (predicted_np[mask] == y_test[mask]).sum() / mask.sum()
        print(f"  {cls_name}: {cls_acc:.1f}% ({mask.sum()} test samples)")

    Path("models/checkpoints").mkdir(exist_ok=True)
    classifier.save_model("models/checkpoints/gesture_model_final.pth")
    print("\nSaved to models/checkpoints/gesture_model_final.pth")

    # Save the real accuracy to a file so it can't get accidentally
    # oversold later -- this is your source of truth.
    with open("models/checkpoints/real_accuracy.txt", "w") as f:
        f.write(f"Held-out test accuracy: {test_accuracy:.1f}%\n")
        f.write(f"Test set size: {len(X_test)} samples\n")
        f.write(f"Train set size: {len(X_train)} samples\n")


if __name__ == "__main__":
    main()

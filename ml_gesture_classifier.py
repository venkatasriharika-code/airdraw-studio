"""
ml_gesture_classifier.py
LSTM-based gesture recognition model that learns temporal patterns
from hand landmark sequences instead of using rule-based logic.
"""
import torch
import torch.nn as nn
import numpy as np
from collections import deque
import json
import os


class GestureLSTM(nn.Module):
    """LSTM model for temporal gesture classification from hand landmarks."""

    def __init__(self, input_size=42, hidden_size=128, num_layers=2, num_classes=5, dropout=0.3):
        super(GestureLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        self.attention = nn.MultiheadAttention(hidden_size, num_heads=4, dropout=dropout)

        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)

        lstm_out = lstm_out.permute(1, 0, 2)
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = attn_out.permute(1, 0, 2)

        pooled = torch.mean(attn_out, dim=1)

        out = self.relu(self.fc1(pooled))
        out = self.dropout(out)
        out = self.fc2(out)

        return out, attn_weights


class GestureDataCollector:
    """Collects and labels gesture data for training."""

    def __init__(self, sequence_length=30, num_classes=5):
        self.sequence_length = sequence_length
        self.num_classes = num_classes
        self.gesture_labels = {
            0: "POINT",
            1: "PALM",
            2: "FIST",
            3: "ROCK",
            4: "THUMBS_UP"
        }
        self.data_buffer = []
        self.label_buffer = []

    def add_sequence(self, landmarks_sequence, label):
        if len(landmarks_sequence) != self.sequence_length:
            return False
        flattened = landmarks_sequence.reshape(len(landmarks_sequence), -1)
        self.data_buffer.append(flattened)
        self.label_buffer.append(label)
        return True

    def get_training_data(self):
        if not self.data_buffer:
            return None, None
        return np.array(self.data_buffer), np.array(self.label_buffer)

    def save_data(self, filepath):
        data = {
            'sequences': [seq.tolist() for seq in self.data_buffer],
            'labels': self.label_buffer,
            'gesture_labels': self.gesture_labels
        }
        with open(filepath, 'w') as f:
            json.dump(data, f)

    def load_data(self, filepath):
        if not os.path.exists(filepath):
            return False
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.data_buffer = [np.array(seq) for seq in data['sequences']]
        self.label_buffer = data['labels']
        self.gesture_labels = {int(k): v for k, v in data['gesture_labels'].items()}
        return True


class MLGestureClassifier:
    """Main classifier that uses the trained LSTM model."""

    def __init__(self, model_path=None, sequence_length=30, confidence_threshold=0.7):
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold
        self.landmark_buffer = deque(maxlen=sequence_length)
        self.gesture_labels = {
            0: "POINT",
            1: "PALM",
            2: "FIST",
            3: "ROCK",
            4: "THUMBS_UP"
        }

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self.model = GestureLSTM().to(self.device)

    def load_model(self, model_path):
        self.model = GestureLSTM().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def save_model(self, model_path):
        if self.model:
            torch.save(self.model.state_dict(), model_path)

    def preprocess_landmarks(self, landmarks):
        points = np.array(landmarks)
        wrist = points[0]
        points = points - wrist
        hand_size = np.linalg.norm(points[9] - points[0])
        if hand_size > 0:
            points = points / hand_size
        return points.flatten()

    def predict(self, landmarks):
        if len(landmarks) != 21:
            return "NONE", 0.0

        processed = self.preprocess_landmarks(landmarks)
        self.landmark_buffer.append(processed)

        if len(self.landmark_buffer) < self.sequence_length:
            return "NONE", 0.0

        sequence = np.array(list(self.landmark_buffer))
        input_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            output, attn_weights = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        gesture_idx = predicted.item()
        confidence = confidence.item()

        if confidence < self.confidence_threshold:
            return "NONE", confidence

        return self.gesture_labels.get(gesture_idx, "NONE"), confidence

    def train(self, train_data, train_labels, epochs=50, batch_size=32, learning_rate=0.001):
        self.model = GestureLSTM().to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        X = torch.FloatTensor(train_data).to(self.device)
        y = torch.LongTensor(train_labels).to(self.device)

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for i in range(0, len(X), batch_size):
                batch_X = X[i:i+batch_size]
                batch_y = y[i:i+batch_size]

                optimizer.zero_grad()
                outputs, _ = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

            if epoch % 10 == 0:
                accuracy = 100 * correct / total
                print(f'Epoch {epoch}, Loss: {total_loss/len(X):.4f}, Train Accuracy: {accuracy:.2f}%')

        self.model.eval()

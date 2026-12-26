"""
sketch_classifier.py
Load and use the trained sketch classification model to identify what the user is drawing.
"""
import torch
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path


class SketchCNN(nn.Module):
    """CNN architecture shared by classifier training and inference."""

    def __init__(self, num_classes=163):
        super(SketchCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(512, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.pool(self.relu(self.bn4(self.conv4(x))))

        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.dropout(self.relu(self.fc3(x)))
        x = self.fc4(x)
        return x


class SketchClassifier:
    """Wrapper for the trained sketch classification model."""
    
    def __init__(self, model_path="models/checkpoints/sketch_classifier_best.pth", device='cpu'):
        self.device = device
        if str(device).startswith('cpu'):
            # Keep inference from oversubscribing small desktop CPUs.
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = None
        self.fast_model = None
        self.label_map = None
        self.num_classes = 0
        self.top_predictions = []
        
        if Path(model_path).exists():
            self.load_model(model_path)
            if self.model is not None and str(device).startswith('cpu'):
                self._load_fast_model(Path(model_path))
        else:
            print(f"No trained model found at {model_path}")

    def _load_fast_model(self, checkpoint):
        """Use the validated int8 model only with its matching source checkpoint."""
        import hashlib
        import json
        path = checkpoint.with_name('sketch_classifier_int8.ts')
        metadata = path.with_suffix('.json')
        if not path.exists() or not metadata.exists():
            return
        try:
            info = json.loads(metadata.read_text(encoding='utf-8'))
            if info['engine'] != torch.backends.quantized.engine:
                return
            digest = hashlib.sha256()
            with checkpoint.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != info['checkpoint_sha256']:
                return
            self.fast_model = torch.jit.load(str(path), map_location='cpu').eval()
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f'[SketchClassifier] Int8 model unavailable: {exc}')

    def _infer(self, inputs):
        if self.fast_model is not None:
            try:
                return self.fast_model(inputs)
            except RuntimeError as exc:
                print(f'[SketchClassifier] Int8 inference failed, using original model: {exc}')
                self.fast_model = None
        return self.model(inputs)
    
    def load_model(self, model_path):
        """Load the trained model and label map."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)

            self.label_map = checkpoint.get('label_map', {})

            state_dict = checkpoint.get('model_state_dict', checkpoint)

            if 'fc4.bias' in state_dict:
                self.num_classes = state_dict['fc4.bias'].shape[0]
            elif 'fc3.bias' in state_dict:
                self.num_classes = state_dict['fc3.bias'].shape[0]
            else:
                self.num_classes = checkpoint.get('num_classes', 167)

            if not isinstance(self.label_map, dict) or len(self.label_map) != self.num_classes:
                self.label_map = {}
                project_root = Path(model_path).resolve().parents[2]
                data_dir = project_root / "data" / "quickdraw"
                category_files = sorted(data_dir.glob("*.npy"))
                if len(category_files) == self.num_classes:
                    self.label_map = {path.stem: idx for idx, path in enumerate(category_files)}

            indexed_labels = {}
            if isinstance(self.label_map, dict):
                for key, value in self.label_map.items():
                    try:
                        idx = int(value) if str(value).isdigit() else int(key)
                        indexed_labels[idx] = str(key) if str(value).isdigit() else str(value)
                    except (TypeError, ValueError):
                        continue
            if set(indexed_labels) != set(range(self.num_classes)):
                raise ValueError(
                    "Checkpoint has no complete label map, and matching QuickDraw "
                    "category files were not found"
                )

            self.model = SketchCNN(num_classes=self.num_classes).to(self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.label_map = indexed_labels

            print(f"[SketchClassifier] Loaded sketch classifier ({self.num_classes} categories)")

        except Exception as e:
            print(f"[SketchClassifier] Error loading model: {e}")
            self.model = None
    
    def preprocess_canvas(self, canvas_image, extent=26):
        """Center the drawing and preserve light colored ink and aspect ratio."""
        from airdraw.recognition.sketch_retrieval import normalize_ink
        if canvas_image.ndim == 3:
            ink = 255 - canvas_image.min(axis=2)
        else:
            ink = 255 - canvas_image
        normalized = normalize_ink(ink, extent=extent).astype(np.float32) / 255.0

        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)

        return tensor.to(self.device)
    
    def classify(self, canvas_image, use_personal=True):
        """Classify the canvas content using trained SketchCNN model."""
        if self.model is None:
            return None, 0.0

        try:
            input_tensor = self.preprocess_canvas(canvas_image)

            if torch.max(input_tensor) < 0.05:
                return None, 0.0

            with torch.inference_mode():
                # Two nearby scales improve robustness to stroke size and
                # padding differences in hand-drawn sketches.
                views = torch.cat((input_tensor, self.preprocess_canvas(canvas_image, extent=28)), dim=0)
                outputs = self._infer(views)
                probabilities = torch.softmax(outputs, dim=1).mean(dim=0, keepdim=True)
                # Low-confidence sketches may be tilted. Add two small rotations
                # while preserving the complete drawing at the canvas edges.
                if float(probabilities.max()) < .75:
                    h, w = canvas_image.shape[:2]
                    pad = max(2, round(max(h, w) * .15))
                    padded = cv2.copyMakeBorder(canvas_image, pad, pad, pad, pad,
                                                cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    ph, pw = padded.shape[:2]
                    rotated = []
                    for angle in (-12, 12):
                        matrix = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, 1)
                        view = cv2.warpAffine(padded, matrix, (pw, ph),
                                              borderValue=(255, 255, 255))
                        rotated.extend((self.preprocess_canvas(view, 26),
                                        self.preprocess_canvas(view, 28)))
                    extra = torch.softmax(self._infer(torch.cat(rotated)), dim=1)
                    probabilities = (probabilities * 2 + extra.sum(dim=0, keepdim=True)) / 6

                # Filled paint obscures the outlines that the sketch CNN learned.
                # Evaluate the boundary view as well as the original ink view.
                from airdraw.recognition.sketch_retrieval import sketch_views
                _, edge_tile = sketch_views(canvas_image)
                if edge_tile is not None and edge_tile.any():
                    edge_tensor = torch.from_numpy(edge_tile.astype(np.float32) / 255.0)[None, None].to(self.device)
                    edge_probs = torch.softmax(self._infer(edge_tensor), dim=1)
                    probabilities = .35 * probabilities + .65 * edge_probs

                top_prob, top_idx = torch.topk(probabilities, 5, dim=1)

            idx_to_category = {}
            if isinstance(self.label_map, dict):
                for k, v in self.label_map.items():
                    if isinstance(v, int) or (isinstance(v, str) and v.isdigit()):
                        idx_to_category[int(v)] = str(k)
                    elif isinstance(k, int) or (isinstance(k, str) and k.isdigit()):
                        idx_to_category[int(k)] = str(v)

            def _clean(cat):
                return cat.replace("_", " ").strip() if cat else "unknown"

            top_predictions = []
            for rank in range(min(5, top_idx.shape[1])):
                idx = top_idx[0][rank].item()
                conf = top_prob[0][rank].item()
                cat = idx_to_category.get(idx, "unknown")
                top_predictions.append((_clean(cat), conf))

            self.top_predictions = top_predictions
            best_cat, best_conf = top_predictions[0] if top_predictions else (None, 0.0)

            # Example matching provides alternatives when a colored or filled
            # drawing differs from the CNN's QuickDraw training style.
            if not hasattr(self, '_retrieval'):
                self._retrieval = None
                try:
                    from airdraw.recognition.sketch_retrieval import SketchRetrieval
                    self._retrieval = SketchRetrieval()
                except (OSError, ValueError):
                    pass
            if self._retrieval:
                from airdraw.recognition.sketch_retrieval import sketch_views
                views = sketch_views(canvas_image)
                matches = (self._retrieval.classify(canvas_image, 5, views=views)
                           if views[1] is not None or best_conf < .45 else [])
                if matches:
                    cnn_scores = {name: float(probabilities[0, idx].item())
                                  for idx, name in self.label_map.items()}
                    if self._retrieval.filled:
                        candidates = [n for n, _ in matches[:2]] + [best_cat]
                    else:
                        candidates = [n for n, _ in top_predictions[:3]]
                        if best_conf < .45 and matches[0][0] not in candidates[:2]:
                            candidates[2] = matches[0][0]
                    names = []
                    for name in candidates + [n for n, _ in matches] + [n for n, _ in top_predictions]:
                        if name not in names:
                            names.append(name)
                        if len(names) >= 3:
                            break
                    self.top_predictions = [(name, cnn_scores.get(name, 0.0)) for name in names]
                    if matches[0][0] != best_cat:
                        best_conf = 0.0
                    best_cat = names[0]

            # Filled illustrations benefit from a semantic image/text model.
            # Keep the trained sketch CNN for line drawings.
            from airdraw.recognition.clip_sketch import (VISION_PATH, LABEL_PATH, ClipSketch, blend_probabilities,
                                     open_label_suggestion)
            if VISION_PATH.exists() and LABEL_PATH.exists():
                from airdraw.recognition.sketch_retrieval import sketch_views
                if 'views' not in locals():
                    views = sketch_views(canvas_image)
                # The local visual encoder also searches a broader vocabulary for
                # line drawings. Keep CNN ranking for lines unless an extra label
                # is a clear match and the CNN is uncertain.
                if not hasattr(self, '_clip'):
                    self._clip = None
                    try:
                        self._clip = ClipSketch()
                    except Exception as exc:
                        print(f"[SketchClassifier] Optional visual model unavailable: {exc}")
                if self._clip is not None:
                    try:
                        clip_scores = self._clip.similarities(canvas_image)
                        cnn_names = [_clean(idx_to_category[i]) for i in range(self.num_classes)]
                        cnn_probs = probabilities[0].detach().cpu().numpy()
                        extra = open_label_suggestion(clip_scores, self._clip.names, cnn_names,
                                                      margin=.015 if views[1] is not None else .03)
                        if views[1] is not None:
                            fused = blend_probabilities(cnn_probs, cnn_names, clip_scores, self._clip.names)
                            order = np.argsort(-fused)[:3]
                            ranked = [(cnn_names[i], float(cnn_probs[i])) for i in order]
                            if extra and float(cnn_probs.max()) < .55:
                                ranked = [(extra, 0.0)] + ranked[:2]
                            # A semantic image encoder can mistake a simple
                            # butterfly outline for a textured unrelated object.
                            # Retain the sketch model's confident prediction.
                            cnn_best = int(cnn_probs.argmax())
                            if float(cnn_probs[cnn_best]) >= .55:
                                ranked = [(cnn_names[i], float(cnn_probs[i]))
                                          for i in np.argsort(-cnn_probs)[:3]]
                            self.top_predictions = ranked
                            best_cat = ranked[0][0]
                            clip_best = int(np.argmax(fused))
                            best_conf = (float(cnn_probs[cnn_best])
                                         if not extra and cnn_best == clip_best
                                         and self._clip.names[int(np.argmax(clip_scores))] == cnn_names[cnn_best]
                                         else 0.0)
                        elif extra:
                            previous = self.top_predictions[:3]
                            if float(cnn_probs.max()) < .65:
                                self.top_predictions = [(extra, 0.0)] + previous[:2]
                                best_cat, best_conf = extra, 0.0
                            else:
                                self.top_predictions = previous[:2] + [(extra, 0.0)]
                    except Exception as exc:
                        print(f"[SketchClassifier] Visual model fallback: {exc}")

            from airdraw.recognition.personal_sketches import PersonalSketches
            try:
                personal = PersonalSketches().match(canvas_image) if use_personal else None
            except (OSError, ValueError, KeyError, TypeError):
                personal = None
            if personal:
                previous = self.top_predictions
                self.top_predictions = [(personal, 0.0)] + [
                    (name, score) for name, score in previous if name.casefold() != personal.casefold()
                ][:2]
                best_cat, best_conf = personal, 0.0

            log_lines = ", ".join(c for c, _ in self.top_predictions[:3])
            print(f"[SketchClassifier] Suggestions: {log_lines}")

            return best_cat, best_conf

        except Exception as e:
            print(f"[SketchClassifier] Error during classification: {e}")
            return None, 0.0


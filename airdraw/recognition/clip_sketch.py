"""Local CLIP suggestions for filled, colored sketches. No image uploads."""
from airdraw.paths import PROJECT_ROOT
from pathlib import Path
import cv2
import numpy as np

ROOT = PROJECT_ROOT / 'models/checkpoints'
VISION_PATH = ROOT / 'clip_vision_int8.onnx'
LABEL_PATH = ROOT / 'clip_sketch_labels.npz'
EXPANDED_LABEL_PATH = ROOT / 'clip_object_labels.npz'
MEAN = np.array([.48145466,.4578275,.40821073],np.float32)
STD = np.array([.26862954,.26130258,.27577711],np.float32)


def preprocess(image):
    if image.ndim == 2:
        image = cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    ink = 255-image.min(2)
    coords = cv2.findNonZero((ink>24).astype(np.uint8))
    if coords is None:
        return np.zeros((3,224,224),np.float32)
    x,y,w,h = cv2.boundingRect(coords)
    side=max(w,h); pad=max(1,round(side*.10))
    square=np.full((side+2*pad,side+2*pad,3),255,np.uint8)
    a=(len(square)-w)//2; b=(len(square)-h)//2
    square[b:b+h,a:a+w]=image[y:y+h,x:x+w]
    rgb=cv2.cvtColor(cv2.resize(square,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1)


class ClipSketch:
    def __init__(self, vision_path=VISION_PATH, label_path=None):
        import onnxruntime as ort
        if label_path is None:
            label_path = EXPANDED_LABEL_PATH if EXPANDED_LABEL_PATH.exists() else LABEL_PATH
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(vision_path),sess_options=options,
                                          providers=['CPUExecutionProvider'])
        with np.load(label_path,allow_pickle=False) as data:
            self.names=data['names'].tolist()
            self.embeddings=data['embeddings'].astype(np.float32)

    def similarities(self, image):
        vector=self.session.run(None,{'pixel_values':preprocess(image)[None]})[0][0]
        vector=vector/max(1e-8,float(np.linalg.norm(vector)))
        return self.embeddings @ vector


def open_label_suggestion(scores, names, cnn_names, margin=.015):
    """Return a distinct open-vocabulary candidate when it clearly exceeds CNN labels."""
    shared = set(cnn_names)
    base = [float(score) for name, score in zip(names, scores) if name in shared]
    if not base:
        return None
    for i in np.argsort(-np.asarray(scores)):
        if names[i] not in shared:
            score = float(scores[i])
            if score >= .22 and score > max(base) + margin:
                return {'monitor (computer equipment) computer monitor': 'computer monitor'}.get(names[i], names[i])
            return None
    return None


def blend_probabilities(cnn_probs, cnn_names, clip_scores, clip_names, weight=.5):
    """Blend only shared categories; return extra CLIP labels separately."""
    lookup={name:i for i,name in enumerate(clip_names)}
    logits=np.array([clip_scores[lookup[name]] if name in lookup else -1
                     for name in cnn_names],np.float32)*120
    clip_probs=np.exp(logits-logits.max())
    clip_probs/=clip_probs.sum()
    return (1-weight)*np.asarray(cnn_probs)+weight*clip_probs

"""Build optional local CLIP embeddings for a broader object vocabulary."""
from airdraw.paths import PROJECT_ROOT
import argparse
from pathlib import Path
import tempfile

import numpy as np

from airdraw.recognition.clip_sketch import LABEL_PATH
from training.prepare_clip_models import download

ROOT = PROJECT_ROOT
VOCAB_PATH = ROOT / 'data' / 'clip_object_vocabulary.json'
EXPANDED_PATH = LABEL_PATH.with_name('clip_object_labels.npz')


def main():
    import json
    import onnxruntime as ort
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=EXPANDED_PATH)
    args = parser.parse_args()
    with np.load(LABEL_PATH, allow_pickle=False) as base:
        names = base['names'].tolist()
        vectors = base['embeddings'].astype(np.float32)
    vocabulary = json.loads(VOCAB_PATH.read_text(encoding='utf-8'))['names']
    seen = {name.casefold() for name in names}
    extra = []
    for name in vocabulary:
        if name.casefold() not in seen:
            seen.add(name.casefold())
            extra.append(name)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        download('onnx/text_model_quantized.onnx', tmp / 'text.onnx')
        download('tokenizer.json', tmp / 'tokenizer.json')
        tokenizer = Tokenizer.from_file(str(tmp / 'tokenizer.json'))
        tokenizer.enable_truncation(max_length=77)
        tokenizer.enable_padding(length=77, pad_id=49407, pad_token='<|endoftext|>')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(tmp / 'text.onnx'), sess_options=options,
                                       providers=['CPUExecutionProvider'])
        summed = np.zeros((len(extra), vectors.shape[1]), np.float32)
        for template in ('a sketch of {}.', 'a drawing of {}.', 'a photo of {}.'):
            for i in range(0, len(extra), 32):
                batch = extra[i:i+32]
                ids = np.array([e.ids for e in tokenizer.encode_batch(
                    [template.format(name) for name in batch])], np.int64)
                output = session.run(None, {'input_ids': ids})[0].astype(np.float32)
                summed[i:i+len(batch)] += output / np.maximum(np.linalg.norm(output, axis=1, keepdims=True), 1e-8)
            print('Encoded', template, flush=True)
        summed /= np.maximum(np.linalg.norm(summed, axis=1, keepdims=True), 1e-8)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, names=np.array(names + extra),
                            embeddings=np.concatenate((vectors, summed)))
    print(f'Saved {len(names) + len(extra)} labels to {args.output}', flush=True)


if __name__ == '__main__':
    main()

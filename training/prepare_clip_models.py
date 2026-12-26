"""Restore the bundled visual encoder or rebuild its label embeddings."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import requests
import numpy as np
from airdraw.recognition.clip_sketch import VISION_PATH, LABEL_PATH

REVISION = '6b7c523703ae26e39be4b03774966f8571c7f523'
BASE = f'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{REVISION}'
HASHES = {
    'onnx/vision_model_quantized.onnx': '583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299',
    'onnx/text_model_quantized.onnx': '73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a',
    'tokenizer.json': 'f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd',
}


def download(name, path):
    digest=hashlib.sha256()
    with requests.get(f'{BASE}/{name}',stream=True,timeout=90) as response:
        response.raise_for_status()
        with Path(path).open('wb') as f:
            for chunk in response.iter_content(1024*1024):
                f.write(chunk)
                digest.update(chunk)
    if digest.hexdigest()!=HASHES[name]:
        Path(path).unlink(missing_ok=True)
        raise RuntimeError(f'Checksum failed for {name}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rebuild-labels',action='store_true',
                        help='Requires tokenizers==0.22.2 and downloads the text encoder temporarily')
    args=parser.parse_args()
    VISION_PATH.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=VISION_PATH.parent) as tmp:
        tmp=Path(tmp)
        if not VISION_PATH.exists():
            target=tmp/'vision.onnx'
            download('onnx/vision_model_quantized.onnx',target)
            target.replace(VISION_PATH)
        if not args.rebuild_labels and LABEL_PATH.exists():
            print('Visual model and labels are ready.')
            return
        from tokenizers import Tokenizer
        import onnxruntime as ort
        from airdraw.recognition.sketch_classifier import SketchClassifier
        download('onnx/text_model_quantized.onnx',tmp/'text.onnx')
        download('tokenizer.json',tmp/'tokenizer.json')
        tokenizer=Tokenizer.from_file(str(tmp/'tokenizer.json'))
        tokenizer.enable_truncation(max_length=77)
        tokenizer.enable_padding(length=77,pad_id=49407,pad_token='<|endoftext|>')
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        session=ort.InferenceSession(str(tmp/'text.onnx'),sess_options=options,
                                     providers=['CPUExecutionProvider'])
        checkpoint=VISION_PATH.parent/'sketch_classifier_best.pth'
        model=SketchClassifier(str(checkpoint))
        names=[model.label_map[i] for i in range(len(model.label_map))]
        names += [n for n in ['sunflower','rose','tulip','daisy','lily','orchid','lotus','marigold']
                  if n not in names]
        embeddings=[]
        for template in ('a sketch of {}.','a drawing of {}.','a photo of {}.'):
            chunks=[]
            for i in range(0,len(names),32):
                ids=np.array([e.ids for e in tokenizer.encode_batch(
                    [template.format(n) for n in names[i:i+32]])],np.int64)
                v=session.run(None,{'input_ids':ids})[0]
                chunks.append(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8))
            embeddings.append(np.concatenate(chunks))
        v=np.mean(embeddings,axis=0)
        v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        np.savez_compressed(LABEL_PATH,names=np.array(names),embeddings=v)
        del session
        print('Visual model and labels are ready.')


if __name__=='__main__':
    main()

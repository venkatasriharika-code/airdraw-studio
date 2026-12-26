"""Compare previous and current routing on held-out simulated filled sketches."""
from airdraw.paths import PROJECT_ROOT
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from airdraw.recognition.sketch_classifier import SketchClassifier
from airdraw.recognition.sketch_retrieval import SketchRetrieval, normalize_ink, sketch_views
from airdraw.recognition.clip_sketch import ClipSketch, blend_probabilities


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--classes',type=int,default=169)
    args=parser.parse_args()
    root=PROJECT_ROOT
    cv2.setNumThreads(1); torch.set_num_threads(2)
    cnn=SketchClassifier(str(root/'models/checkpoints/sketch_classifier_best.pth'))
    clip=ClipSketch()
    retrieval=SketchRetrieval()
    names=[cnn.label_map[i] for i in range(len(cnn.label_map))]
    lookup={n:i for i,n in enumerate(names)}
    files=[p for p in sorted((root/'data/quickdraw').glob('*.npy')) if p.stem in lookup]
    rng=np.random.default_rng(746)
    selected=sorted(rng.choice(len(files),min(max(1,args.classes),len(files)),replace=False))
    images=[]; labels=[]; tiles=[]
    for i in selected:
        path=files[i]
        ink=cv2.resize(np.load(path,mmap_mode='r')[910].reshape(28,28),(180,180))
        canvas=np.full((240,240,3),255,np.uint8)
        mask=(ink>60).astype(np.uint8)*255
        closed=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        color=tuple(int(x) for x in rng.integers(30,220,3))
        cv2.drawContours(canvas,[c+np.array([[[30,30]]]) for c in contours
                                 if cv2.contourArea(c)>80],-1,color,-1)
        for c,v in enumerate((30,80,130)):
            canvas[30:210,30:210,c]=np.minimum(canvas[30:210,30:210,c],
                255-(ink.astype(np.float32)*(255-v)/255).astype(np.uint8))
        mask=255-canvas.min(2)
        tiles.append(np.stack((normalize_ink(mask,26),normalize_ink(mask,28))))
        images.append(canvas); labels.append(lookup[path.stem])
    x=torch.from_numpy(np.stack(tiles).astype(np.float32)/255).reshape(-1,1,28,28)
    with torch.inference_mode():
        probs=torch.cat([cnn.model(b).softmax(1) for b in x.split(16)])
        probs=probs.reshape(-1,2,len(names)).mean(1).numpy()
    counts=np.zeros((2,2),int)
    for image,p,label in zip(images,probs,labels):
        order=np.argsort(-p)[:5]
        old=[names[i] for i in order[:3]]
        new=old.copy()
        views=sketch_views(image)
        if views[1] is not None or p[order[0]]<.45:
            matches=retrieval.classify(image,5,views=views)
            if matches and views[1] is not None:
                old=list(dict.fromkeys([matches[0][0],matches[1][0]]+
                    [names[i] for i in order]+[n for n,_ in matches]))[:3]
            elif matches and matches[0][0] not in old[:2]:
                old[2]=matches[0][0]
            new=old.copy()
        if views[1] is not None:
            scores=clip.similarities(image)
            fused=blend_probabilities(p,names,scores,clip.names)
            new=[names[i] for i in np.argsort(-fused)[:3]]
            extra=[(clip.names[i],float(scores[i])) for i in np.argsort(-scores)
                   if clip.names[i] not in lookup]
            base=[float(scores[i]) for i,n in enumerate(clip.names) if n in lookup]
            if extra and base and extra[0][1]>max(base)+.015:
                new=[extra[0][0]]+new[:2]
        for row,pred in enumerate((old,new)):
            counts[row,0]+=pred[0]==names[label]
            counts[row,1]+=names[label] in pred
    print(f'Simulated filled sketches: {len(labels)}')
    print(f'Previous top-1/top-3: {counts[0].tolist()}')
    print(f'Current top-1/top-3: {counts[1].tolist()}')


if __name__=='__main__':
    main()

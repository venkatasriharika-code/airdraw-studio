import cv2, numpy as np, torch
from pathlib import Path
from airdraw.recognition.sketch_classifier import SketchClassifier
cv2.setNumThreads(1); torch.set_num_threads(1)
m=SketchClassifier('models/checkpoints/sketch_classifier_best.pth')
files=[p for p in sorted(Path('data/quickdraw').glob('*.npy')) if p.stem in set(m.label_map.values())]
rng=np.random.default_rng(521)
indices=rng.choice(len(files),min(50,len(files)),replace=False)
counts=np.zeros(4,int)
lookup={v:k for k,v in m.label_map.items()}
with torch.inference_mode():
 for i in indices:
  p=files[i]; ink=np.load(p,mmap_mode='r')[-8].reshape(28,28)
  ink=cv2.resize(ink,(180,180))
  canvas=np.full((240,240,3),255,np.uint8)
  canvas[30:210,30:210]=255-ink[:,:,None]
  angle=int(rng.integers(-20,21))
  canvas=cv2.warpAffine(canvas,cv2.getRotationMatrix2D((120,120),angle,1),(240,240),borderValue=(255,255,255))
  def predict(im):
   return m.model(torch.cat([m.preprocess_canvas(im,26),m.preprocess_canvas(im,28)])).softmax(1).mean(0)
  base=predict(canvas)
  variants=[canvas]
  for a in (-12,12):
   variants.append(cv2.warpAffine(canvas,cv2.getRotationMatrix2D((120,120),a,1),(240,240),borderValue=(255,255,255)))
  fused=torch.stack([base]+[predict(v) for v in variants[1:]]).mean(0)
  for j,pr in enumerate((base,fused)):
   top=pr.topk(3).indices.tolist()
   counts[2*j]+=top[0]==lookup[p.stem]; counts[2*j+1]+=lookup[p.stem] in top
print('Rotated held-out 50: baseline top1/top3, ensemble top1/top3',counts.tolist())

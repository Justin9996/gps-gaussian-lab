import glob
import os

import cv2
import numpy as np

paths = sorted(glob.glob('experiments/gps_plus/show_free_s1a6/*.jpg'))[:50]
imgs = []
for p in paths:
    img = cv2.imread(p)
    if img is not None:
        imgs.append((p, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))

scores = []
for i in range(1, len(imgs)):
    p0, g0 = imgs[i - 1]
    p1, g1 = imgs[i]
    h, w = g0.shape
    x0 = int(w * 0.35)
    x1 = int(w * 0.65)
    c0 = g0[:, x0:x1]
    c1 = g1[:, x0:x1]
    s = float(np.mean(np.abs(c1.astype(np.float32) - c0.astype(np.float32))))
    scores.append((i, os.path.basename(p1), s))

worst = sorted(scores, key=lambda x: x[2], reverse=True)[:10]
print('top10_center_flicker_frames')
for idx, name, score in worst:
    print(f'idx={idx:02d}, frame={name}, score={score:.3f}')

import glob
import os

import cv2

imgs = sorted(glob.glob('processed_data/test/s1a6_process/img/*/0.jpg'))[:10]
for p in imgs:
    q = p.replace('/0.jpg', '/1.jpg')
    a = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(q, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        continue
    a_nonblack = float((a > 5).mean())
    b_nonblack = float((b > 5).mean())
    print(os.path.basename(os.path.dirname(p)), a.shape, float(a.mean()), a_nonblack, float(b.mean()), b_nonblack)

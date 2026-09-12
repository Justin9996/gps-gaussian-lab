import glob
import os

import cv2
import numpy as np


def frame_quality(sample_dir):
    l = cv2.imread(os.path.join(sample_dir, '0.jpg'), cv2.IMREAD_GRAYSCALE)
    r = cv2.imread(os.path.join(sample_dir, '1.jpg'), cv2.IMREAD_GRAYSCALE)
    if l is None or r is None:
        return None

    orb = cv2.ORB_create(2500)
    k1, d1 = orb.detectAndCompute(l, None)
    k2, d2 = orb.detectAndCompute(r, None)
    if d1 is None or d2 is None:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = bf.match(d1, d2)
    if len(ms) < 20:
        return None

    ms = sorted(ms, key=lambda m: m.distance)[:300]
    dy = []
    for m in ms:
        p1 = k1[m.queryIdx].pt
        p2 = k2[m.trainIdx].pt
        if abs(p1[0] - p2[0]) < 600:
            dy.append(abs(p1[1] - p2[1]))
    if len(dy) == 0:
        return None
    return float(np.median(dy))


def main():
    root = 'processed_data/test/s1a6_process/img'
    samples = sorted([d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d)])
    for s in samples:
        name = os.path.basename(s)
        q = frame_quality(s)
        if q is None:
            print(f'{name}\tNone')
        else:
            print(f'{name}\t{q:.3f}')


if __name__ == '__main__':
    main()

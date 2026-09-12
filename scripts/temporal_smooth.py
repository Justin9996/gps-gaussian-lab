import os
import glob
import cv2
import numpy as np
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-i', '--input-dir', required=True)
parser.add_argument('-o', '--output-dir', required=True)
parser.add_argument('--alpha', type=float, default=0.5, help='EMA alpha (0..1)')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)
paths = sorted(glob.glob(os.path.join(args.input_dir, '*.jpg')))
if len(paths) == 0:
    raise FileNotFoundError(args.input_dir)

prev = None
count = 0
for p in paths:
    img = cv2.imread(p).astype(np.float32)
    if prev is None:
        prev = img
    else:
        prev = args.alpha * img + (1.0 - args.alpha) * prev
    out = np.clip(prev, 0, 255).astype(np.uint8)
    name = os.path.basename(p)
    cv2.imwrite(os.path.join(args.output_dir, name), out)
    count += 1

print(f'saved {count} smoothed frames to {args.output_dir}')

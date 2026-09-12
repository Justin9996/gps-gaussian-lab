import argparse
import glob
import os

import cv2
import numpy as np


def compute_vertical_disparity(sample_dir):
    left_path = os.path.join(sample_dir, '0.jpg')
    right_path = os.path.join(sample_dir, '1.jpg')
    left = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        return None

    orb = cv2.ORB_create(3000)
    kp1, des1 = orb.detectAndCompute(left, None)
    kp2, des2 = orb.detectAndCompute(right, None)
    if des1 is None or des2 is None:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    if len(matches) < 20:
        return None

    matches = sorted(matches, key=lambda m: m.distance)[:400]
    dy = []
    for m in matches:
        p1 = kp1[m.queryIdx].pt
        p2 = kp2[m.trainIdx].pt
        # Keep plausible stereo correspondences and suppress outliers.
        if abs(p1[0] - p2[0]) < 600:
            dy.append(abs(p1[1] - p2[1]))
    if not dy:
        return None
    return float(np.median(dy))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dir', required=True, help='processed_data/.../img directory')
    parser.add_argument('--limit', type=int, default=30, help='number of samples to evaluate')
    args = parser.parse_args()

    samples = sorted([p for p in glob.glob(os.path.join(args.dir, '*')) if os.path.isdir(p)])[: args.limit]
    values = []
    for sample in samples:
        v = compute_vertical_disparity(sample)
        if v is not None:
            values.append(v)

    print(f'checked_samples={len(samples)}')
    print(f'valid_samples={len(values)}')
    if values:
        print(f'median_vertical_disparity_px={float(np.median(values)):.3f}')
        print(f'p90_vertical_disparity_px={float(np.percentile(values, 90)):.3f}')
        print(f'max_vertical_disparity_px={float(np.max(values)):.3f}')
    else:
        print('no_valid_matches=true')


if __name__ == '__main__':
    main()

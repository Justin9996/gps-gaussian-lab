import argparse
import glob
import os
from statistics import mean

import cv2
import numpy as np


def blockiness_score(gray):
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    v_edges = []
    v_inner = []
    for x in range(8, w, 8):
        v_edges.append(np.mean(np.abs(gray[:, x] - gray[:, x - 1])))
    for x in range(1, w):
        if x % 8 != 0:
            v_inner.append(np.mean(np.abs(gray[:, x] - gray[:, x - 1])))

    h_edges = []
    h_inner = []
    for y in range(8, h, 8):
        h_edges.append(np.mean(np.abs(gray[y, :] - gray[y - 1, :])))
    for y in range(1, h):
        if y % 8 != 0:
            h_inner.append(np.mean(np.abs(gray[y, :] - gray[y - 1, :])))

    edge_strength = mean(v_edges + h_edges) if (v_edges or h_edges) else 0.0
    inner_strength = mean(v_inner + h_inner) if (v_inner or h_inner) else 1e-6
    return float(edge_strength / (inner_strength + 1e-6))


def laplacian_sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def temporal_flicker(frames_gray):
    if len(frames_gray) < 2:
        return 0.0
    diffs = []
    for i in range(1, len(frames_gray)):
        diffs.append(float(np.mean(np.abs(frames_gray[i].astype(np.float32) - frames_gray[i - 1].astype(np.float32)))))
    return float(mean(diffs))


def read_frames(folder, limit):
    paths = sorted(glob.glob(os.path.join(folder, '*.jpg')))
    if limit > 0:
        paths = paths[:limit]
    imgs = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is not None:
            imgs.append(img)
    return imgs


def analyze(frames):
    if not frames:
        return None

    gray_full = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    h, w = gray_full[0].shape
    x0 = int(w * 0.35)
    x1 = int(w * 0.65)
    gray_center = [g[:, x0:x1] for g in gray_full]

    full_sharp = mean([laplacian_sharpness(g) for g in gray_full])
    center_sharp = mean([laplacian_sharpness(g) for g in gray_center])

    full_block = mean([blockiness_score(g) for g in gray_full])
    center_block = mean([blockiness_score(g) for g in gray_center])

    full_flicker = temporal_flicker(gray_full)
    center_flicker = temporal_flicker(gray_center)

    return {
        'frame_count': len(frames),
        'full_sharpness': full_sharp,
        'center_sharpness': center_sharp,
        'full_blockiness': full_block,
        'center_blockiness': center_block,
        'full_flicker': full_flicker,
        'center_flicker': center_flicker,
    }


def print_report(name, m):
    print(f'[{name}]')
    for k, v in m.items():
        if isinstance(v, float):
            print(f'{k}={v:.4f}')
        else:
            print(f'{k}={v}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ref', required=True, help='reference folder, e.g., show_free_example_data')
    parser.add_argument('--cur', required=True, help='current folder, e.g., show_free_s1a6')
    parser.add_argument('--limit', type=int, default=50)
    args = parser.parse_args()

    ref_frames = read_frames(args.ref, args.limit)
    cur_frames = read_frames(args.cur, args.limit)

    ref_m = analyze(ref_frames)
    cur_m = analyze(cur_frames)
    if ref_m is None or cur_m is None:
        raise RuntimeError('Empty frame folder for comparison')

    print_report('REFERENCE', ref_m)
    print_report('CURRENT', cur_m)

    print('[DELTA current/reference]')
    keys = ['full_sharpness', 'center_sharpness', 'full_blockiness', 'center_blockiness', 'full_flicker', 'center_flicker']
    for k in keys:
        ratio = cur_m[k] / (ref_m[k] + 1e-6)
        print(f'{k}_ratio={ratio:.4f}')


if __name__ == '__main__':
    main()

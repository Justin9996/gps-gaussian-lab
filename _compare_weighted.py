import cv2
import numpy as np
import os

folder_original = 'experiments/gps_plus/show_free_custom_data_before_converge'
folder_weighted = 'experiments/gps_plus/show_free_custom_data'

print('=' * 70)
print('THREE-WAY COMPARISON')
print('  ORIGINAL      = no converge, concat both views equally')
print('  WEIGHTED       = no converge, opacity scale by interp ratio')
print('=' * 70)

# 1. Frame-to-frame differences
print()
print('--- Frame-to-frame mean pixel difference ---')
for label, folder in [('ORIGINAL', folder_original), ('WEIGHTED', folder_weighted)]:
    prev = None
    diffs = []
    for i in range(40):
        img = cv2.imread(os.path.join(folder, f'{i:03d}.jpg'))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diffs.append(np.abs(gray - prev).mean())
        prev = gray
    if diffs:
        print(f'  {label:12s}: mean={np.mean(diffs):.1f}  std={np.std(diffs):.1f}  range=[{np.min(diffs):.1f}, {np.max(diffs):.1f}]')

# 2. Optical flow between frames
print()
print('--- Inter-frame optical flow X (px) ---')
for label, folder in [('ORIGINAL', folder_original), ('WEIGHTED', folder_weighted)]:
    flows_x = []
    for start in range(0, 35, 5):
        img1 = cv2.imread(os.path.join(folder, f'{start:03d}.jpg'))
        img2 = cv2.imread(os.path.join(folder, f'{start+1:03d}.jpg'))
        if img1 is None or img2 is None:
            continue
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        fp = dict(maxCorners=200, qualityLevel=0.3, minDistance=7, blockSize=7)
        p0 = cv2.goodFeaturesToTrack(gray1, mask=None, **fp)
        if p0 is not None:
            p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None)
            if p1 is not None and st is not None:
                good = st.ravel() == 1
                if good.sum() > 0:
                    dx = (p1[good,0,0] - p0[good,0,0]).mean()
                    flows_x.append(dx)
    if flows_x:
        print(f'  {label:12s}: mean_dx={np.mean(flows_x):.1f}  range=[{np.min(flows_x):.1f}, {np.max(flows_x):.1f}]')

# 3. Dark region count (ghosting indicator)
print()
print('--- Dark region count in torso slice (expect 1-2) ---')
for label, folder in [('ORIGINAL', folder_original), ('WEIGHTED', folder_weighted)]:
    counts = []
    for name in ['000', '010', '020', '025']:
        img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        y = int(h * 0.55)
        band = gray[y:y+40, :].mean(axis=0)
        bg = np.percentile(band, 80)
        dark = band < (bg - 20)
        in_dark = False
        count = 0
        for v in dark:
            if v and not in_dark:
                count += 1
                in_dark = True
            elif not v:
                in_dark = False
        counts.append(count)
    print(f'  {label:12s}: {counts}')

# 4. Per-frame ORIGINAL vs WEIGHTED difference
print()
print('--- ORIGINAL vs WEIGHTED per-frame pixel diff ---')
for i in [0, 5, 10, 15, 19, 20, 25, 30, 35, 39]:
    orig = cv2.imread(os.path.join(folder_original, f'{i:03d}.jpg'))
    new = cv2.imread(os.path.join(folder_weighted, f'{i:03d}.jpg'))
    if orig is not None and new is not None:
        orig_g = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
        new_g = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.abs(orig_g - new_g).mean()
        label = ''
        if i == 0:
            label = ' (should be ~0: left cam, only lmain)'
        elif i == 19:
            label = ' (should be ~0: right cam, only rmain)'
        elif i == 10:
            label = ' (ratio~0.53: both contribute)'
        print(f'  Frame {i:03d}: diff={diff:.2f}{label}')

# 5. Image stats
print()
print('--- Image quality stats ---')
for label, folder in [('ORIGINAL', folder_original), ('WEIGHTED', folder_weighted)]:
    means, stds, lap_vars = [], [], []
    for i in range(0, 40, 5):
        img = cv2.imread(os.path.join(folder, f'{i:03d}.jpg'))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        means.append(gray.mean())
        stds.append(gray.std())
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_vars.append(lap.var())
    if means:
        print(f'  {label:12s}: brightness={np.mean(means):.0f}  contrast={np.mean(stds):.0f}  sharpness={np.mean(lap_vars):.0f}')

print()
print('Done!')

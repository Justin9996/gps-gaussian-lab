import cv2
import numpy as np
import os

folder_new = 'experiments/gps_plus/show_free_custom_data'
folder_old = 'experiments/gps_plus/show_free_custom_data_before_converge'

print('=' * 70)
print('BEFORE vs AFTER --converge 7 COMPARISON')
print('=' * 70)

# 1. Frame-to-frame difference comparison
print()
print('--- Frame-to-frame mean difference ---')
for label, folder in [('BEFORE', folder_old), ('AFTER', folder_new)]:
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
        print(f'  {label}: mean={np.mean(diffs):.1f}  min={np.min(diffs):.1f}  max={np.max(diffs):.1f}  std={np.std(diffs):.1f}')

# 2. Optical flow between consecutive frames
print()
print('--- Inter-frame optical flow (X displacement in px) ---')
for label, folder in [('BEFORE', folder_old), ('AFTER', folder_new)]:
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
        print(f'  {label}: mean_dx={np.mean(flows_x):.1f}  min={np.min(flows_x):.1f}  max={np.max(flows_x):.1f}')

# 3. Edge direction ratio at key frames
print()
print('--- Strong-edge direction ratio (grad_x/grad_y) ---')
print('  (>1 = horizontal edges dominate, <1 = vertical edges dominate)')
for label, folder in [('BEFORE', folder_old), ('AFTER', folder_new)]:
    ratios = []
    for name in ['000', '010', '020', '025']:
        img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(sx**2 + sy**2)
        thr = np.percentile(mag, 95)
        strong = mag > thr
        if strong.sum() > 0:
            ratios.append(np.abs(sx[strong]).mean() / (np.abs(sy[strong]).mean() + 1e-8))
    if ratios:
        ratio_strs = [f'{r:.3f}' for r in ratios]
        print(f'  {label}: ratios={ratio_strs}  mean={np.mean(ratios):.3f}')

# 4. Image statistics
print()
print('--- Image brightness and contrast ---')
for label, folder in [('BEFORE', folder_old), ('AFTER', folder_new)]:
    means, stds = [], []
    for i in range(0, 40, 5):
        img = cv2.imread(os.path.join(folder, f'{i:03d}.jpg'))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        means.append(gray.mean())
        stds.append(gray.std())
    if means:
        print(f'  {label}: mean_brightness={np.mean(means):.0f}  mean_contrast={np.mean(stds):.0f}')

# 5. Compare specific frame pairs (same frame index, before vs after)
print()
print('--- Per-frame BEFORE vs AFTER difference ---')
for i in [0, 10, 19, 20, 25, 30]:
    old = cv2.imread(os.path.join(folder_old, f'{i:03d}.jpg'))
    new = cv2.imread(os.path.join(folder_new, f'{i:03d}.jpg'))
    if old is not None and new is not None:
        old_g = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY).astype(np.float32)
        new_g = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.abs(old_g - new_g).mean()
        print(f'  Frame {i:03d}: BEFORE vs AFTER pixel_diff = {diff:.2f}')

# 6. Horizontal slice dark region count
print()
print('--- Dark region count in torso slice ---')
for label, folder in [('BEFORE', folder_old), ('AFTER', folder_new)]:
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
    print(f'  {label}: {counts}  (expect 1-2 for clean single person)')

print()
print('Done!')

import cv2
import numpy as np
import os

folder = 'experiments/gps_plus/show_free_custom_data'

print('=' * 60)
print('FRAME-TO-FRAME DIFFERENCE ANALYSIS')
print('=' * 60)
prev = None
for i in range(40):
    img = cv2.imread(os.path.join(folder, f'{i:03d}.jpg'))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if prev is not None:
        diff = np.abs(gray - prev).mean()
        marker = ' <-- JUMP' if diff > 8 else ''
        print(f'  {i-1:03d}->{i:03d}: mean_diff={diff:.2f}{marker}')
    prev = gray

print()
print('=' * 60)
print('STRUCTURAL: 000 vs 025 at strong edges')
print('=' * 60)
for name in ['000', '025']:
    img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sobel_x**2 + sobel_y**2)
    thr = np.percentile(mag, 95)
    strong = mag > thr
    ex = np.abs(sobel_x[strong]).mean()
    ey = np.abs(sobel_y[strong]).mean()
    print(f'  {name}.jpg: strong edges |grad_x|={ex:.2f} |grad_y|={ey:.2f} ratio={ex/ey:.3f}')

print()
print('=' * 60)
print('HORIZONTAL SLICE PEAK COUNT')
print('(2 peaks = single silhouette, 4+ peaks = doubled)')
print('=' * 60)
for name in ['000', '010', '020', '025', '026']:
    img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    y_pos = int(h * 0.55)
    band = gray[y_pos:y_pos+40, :].mean(axis=0)
    band_grad = np.abs(np.diff(band))
    thr = band_grad.mean() + band_grad.std()
    peaks = (band_grad > thr).sum()
    print(f'  {name}.jpg y={y_pos}: gradient_peaks={peaks} max_grad={band_grad.max():.1f}')

print()
print('=' * 60)
print('INTER-FRAME MOTION (film sliding measure)')
print('=' * 60)
for start in [0, 10, 19, 25]:
    img1 = cv2.imread(os.path.join(folder, f'{start:03d}.jpg'))
    img2 = cv2.imread(os.path.join(folder, f'{start+1:03d}.jpg'))
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    fp = dict(maxCorners=200, qualityLevel=0.3, minDistance=7, blockSize=7)
    p0 = cv2.goodFeaturesToTrack(gray1, mask=None, **fp)
    if p0 is not None:
        p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None)
        if p1 is not None and st is not None:
            good = st.ravel() == 1
            dx = (p1[good,0,0] - p0[good,0,0]).mean()
            dy = (p1[good,0,1] - p0[good,0,1]).mean()
            print(f'  {start:03d}->{start+1:03d}: flow=({dx:+.2f},{dy:+.2f}) px, n={good.sum()}')
        else:
            print(f'  {start:03d}->{start+1:03d}: LK failed')
    else:
        print(f'  {start:03d}->{start+1:03d}: no features')

print()
print('=' * 60)
print('BACKGROUND MOTION vs FOREGROUND SEPARATION')
print('=' * 60)
# Check if background moves consistently (film sliding)
for name in ['000', '010', '020', '030']:
    img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Divide image into 3x3 grid and check mean brightness per cell
    # If film is sliding, left/right columns should shift brightness
    cell_h, cell_w = h // 3, w // 3
    for row_i in range(3):
        for col_j in range(3):
            cell = gray[row_i*cell_h:(row_i+1)*cell_h, col_j*cell_w:(col_j+1)*cell_w]
            if row_i == 1:  # Only print middle row
                print(f'  {name} cell({row_i},{col_j}): mean={cell.mean():.0f} std={cell.std():.0f}', end='  ')
    print()

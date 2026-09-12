import cv2
import numpy as np
import os

folder_original = 'experiments/gps_plus/show_free_custom_data_before_converge'
folder_weighted = 'experiments/gps_plus/show_free_custom_data'

print('GHOSTING ANALYSIS: Lower values = less ghosting')
print('=' * 60)

for label, folder in [('ORIGINAL', folder_original), ('WEIGHTED', folder_weighted)]:
    print(f'\n--- {label} ---')
    for name in ['000', '010', '020', '025', '030']:
        img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # 1. Laplacian variance (lower = cleaner when ghosting is the main artifact)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = lap.var()

        # 2. Edge density: % of pixels that are edges
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        edge_pct = (edges > 0).mean() * 100

        # 3. Horizontal autocorrelation "secondary peak" strength
        # A clean image has a strong single peak. A ghosted image has a weaker main peak
        # and a secondary peak at the ghost offset.
        center = gray[h//4:3*h//4, w//4:3*w//4].astype(np.float32)
        acors = []
        for row in center[::10]:
            rc = row - row.mean()
            if rc.std() > 5:  # Skip uniform rows
                acor = np.correlate(rc, rc, mode='same')
                acor = acor / (acor.max() + 1e-8)
                acors.append(acor)
        if acors:
            mean_acor = np.mean(acors, axis=0)
            mid = len(mean_acor) // 2
            # Main peak sharpness: width at half max
            half_max = 0.5
            left_half = mid
            right_half = mid
            for j in range(mid, 0, -1):
                if mean_acor[j] < half_max:
                    left_half = j
                    break
            for j in range(mid, len(mean_acor)):
                if mean_acor[j] < half_max:
                    right_half = j
                    break
            peak_width = right_half - left_half

            # Secondary peak strength at 10-50px offset
            sec_peak = mean_acor[mid+10:mid+80].max() if mid+80 < len(mean_acor) else 0
        else:
            peak_width = -1
            sec_peak = -1

        # 4. Horizontal gradient concentration (ghosting creates extra vertical edges)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gx_mag = np.abs(gx).mean()
        gy_mag = np.abs(gy).mean()

        print(f'  {name}: lap_var={lap_var:5.0f}  edge%={edge_pct:4.1f}  acor_width={peak_width:4.0f}  sec_peak={sec_peak:.3f}  |gx|/|gy|={gx_mag/gy_mag:.3f}')

# 5. Compute "ghosting score" = normalized combination of the above
print()
print('=' * 60)
print('GHOSTING SCORE (lower = less ghosting, 0 = clean)')
print('=' * 60)
for label, folder in [('ORIGINAL', folder_original), ('WEIGHTED', folder_weighted)]:
    scores = []
    for name in ['000', '010', '020', '025', '030']:
        img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = lap.var()

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # Normalize metrics relative to frame 000 (clean reference)
        # Ghosting score = combination of lap_var and horizontal gradient excess
        score = lap_var / 4.0 + (np.abs(gx).mean() / (np.abs(gy).mean() + 1e-8)) * 0.5
        scores.append(score)
    score_strs = [f'{s:.2f}' for s in scores]
    print(f'  {label}: frames={score_strs}  avg={np.mean(scores):.2f}')

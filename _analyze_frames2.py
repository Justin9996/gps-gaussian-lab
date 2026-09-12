import cv2
import numpy as np
import os

folder = 'experiments/gps_plus/show_free_custom_data'

# ============================================
# Generate diagnostic visualizations
# ============================================

# 1. Frame-to-frame overlay: show how much the image shifts per frame
img0 = cv2.imread(os.path.join(folder, '000.jpg'))
img10 = cv2.imread(os.path.join(folder, '010.jpg'))
img20 = cv2.imread(os.path.join(folder, '020.jpg'))
img25 = cv2.imread(os.path.join(folder, '025.jpg'))

# Composite: 000 (red) + 020 (cyan) to show shift/camera slide
gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
gray20 = cv2.cvtColor(img20, cv2.COLOR_BGR2GRAY)
composite = np.zeros((img0.shape[0], img0.shape[1], 3), dtype=np.uint8)
composite[:,:,2] = gray0.astype(np.uint8)  # Red channel = frame 000
composite[:,:,0] = gray20.astype(np.uint8)  # Blue channel = frame 020 (not cyan, but clearly different)
composite[:,:,1] = np.minimum(gray0, gray20).astype(np.uint8) // 4  # Dim green where both overlap

cv2.imwrite(os.path.join(folder, '_diag_000vs020_overlay.png'), composite)
print("Created: _diag_000vs020_overlay.png (red=frame000, blue=frame020)")

# 2. Edge comparison: 000 vs 025
for name, title in [('000', 'clean_ref'), ('025', 'ghosted')]:
    img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    # Color edges red for visibility
    edge_color = np.zeros_like(img)
    edge_color[:,:,2] = edges
    overlay = cv2.addWeighted(img, 0.7, edge_color, 0.3, 0)
    cv2.imwrite(os.path.join(folder, f'_diag_{name}_edges.png'), overlay)
    print(f'Created: _diag_{name}_edges.png')

# 3. Difference map: 000 vs 025 (different person pose, same camera position?)
# Actually, 000 and 025 use DIFFERENT input frames at DIFFERENT interpolation ratios
# Let's instead compare frames that are ADJACENT to see ghosting changes
for pair in [('019', '020'), ('024', '025'), ('025', '026')]:
    a = cv2.imread(os.path.join(folder, f'{pair[0]}.jpg')).astype(np.float32)
    b = cv2.imread(os.path.join(folder, f'{pair[1]}.jpg')).astype(np.float32)
    diff = np.abs(a - b)
    # Amplify for visibility
    diff_vis = np.clip(diff * 3, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(folder, f'_diag_diff_{pair[0]}vs{pair[1]}.png'), diff_vis)
    print(f'Created: _diag_diff_{pair[0]}vs{pair[1]}.png (amplified 3x)')

# 4. Horizontal profile: trace brightness across a row to detect ghosting
# Compare row profiles between frame 000 and frame 025
print()
print('HORIZONTAL INTENSITY PROFILES (torso region):')
for name in ['000', '010', '020', '025']:
    img = cv2.imread(os.path.join(folder, f'{name}.jpg'))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    y = int(h * 0.55)
    profile = gray[y:y+40, :].mean(axis=0)
    # Find local minima (silhouette boundaries should be dark)
    # Smooth profile
    from scipy.ndimage import uniform_filter1d
    profile_smooth = uniform_filter1d(profile.astype(float), 10)
    profile_grad = np.abs(np.diff(profile_smooth))
    # Count peaks in gradient
    thr = profile_grad.mean() + 0.5 * profile_grad.std()
    gradient_peaks = []
    for i in range(1, len(profile_grad)-1):
        if profile_grad[i] > thr and profile_grad[i] > profile_grad[i-1] and profile_grad[i] > profile_grad[i+1]:
            gradient_peaks.append(i)
    bg_level = np.percentile(profile, 80)
    dark_regions = profile < (bg_level - 20)
    # Count contiguous dark regions
    in_dark = False
    dark_count = 0
    for v in dark_regions:
        if v and not in_dark:
            dark_count += 1
            in_dark = True
        elif not v:
            in_dark = False
    print(f'  {name}: dark_regions={dark_count}, gradient_peaks={len(gradient_peaks)}, bg_level={bg_level:.0f}')
    print(f'    gradient_peak_positions: {gradient_peaks}')

print()
print('All diagnostic images saved to show_free_custom_data/_diag_*.png')

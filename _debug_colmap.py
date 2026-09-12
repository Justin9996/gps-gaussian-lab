import sys
sys.path.insert(0, '/mnt/d/26dachuang/code/GPS_plus-main/data_process')
from colmap_read_model import read_cameras_binary, read_images_binary
import numpy as np

root = '/mnt/d/26dachuang/code/GPS_plus-main/gaussian-splatting/dataset'
camdata = read_cameras_binary(f'{root}/sparse/0/cameras.bin')
imdata = read_images_binary(f'{root}/sparse/0/images.bin')

# Camera intrinsics
for cid, cam in camdata.items():
    print(f'Camera {cid}: model={cam.model}, width={cam.width}, height={cam.height}')
    print(f'  params={cam.params}')

print()

# Get all cam0 and cam1 extrinsics
extr0_list = []
extr1_list = []
for k, im in imdata.items():
    if 'cam0' in im.name:
        R = im.qvec2rotmat()
        t = im.tvec.reshape(3, 1)
        center = (-R.T @ t).flatten()
        extr0_list.append((im.name, R, t, center))
    elif 'cam1' in im.name:
        R = im.qvec2rotmat()
        t = im.tvec.reshape(3, 1)
        center = (-R.T @ t).flatten()
        extr1_list.append((im.name, R, t, center))

# Show first few
for name, R, t, center in extr0_list[:3]:
    print(f'{name}: center={center}, R_diag={np.diag(R)}')
print('...')
for name, R, t, center in extr1_list[:3]:
    print(f'{name}: center={center}, R_diag={np.diag(R)}')

# Compute statistics
c0_centers = np.array([c for _, _, _, c in extr0_list])
c1_centers = np.array([c for _, _, _, c in extr1_list])
avg_c0 = c0_centers.mean(axis=0)
avg_c1 = c1_centers.mean(axis=0)
baseline_vec = avg_c1 - avg_c0
print(f'\nAvg cam0 center: {avg_c0}')
print(f'Avg cam1 center: {avg_c1}')
print(f'Baseline vector: {baseline_vec}')
print(f'Baseline X: {abs(baseline_vec[0]):.4f} (should be ~0.5m)')
print(f'Baseline Y: {abs(baseline_vec[1]):.4f} (should be ~0!)')
print(f'Baseline Z: {abs(baseline_vec[2]):.4f} (should be ~0!)')
print(f'Total baseline: {np.linalg.norm(baseline_vec):.4f}')

# Show rotation of first frame
R0 = extr0_list[0][1]
R1 = extr1_list[0][1]
print(f'\ncam0 R:\n{R0}')
print(f'cam1 R:\n{R1}')
R_rel = R1 @ R0.T
print(f'R_rel (cam1 wrt cam0):\n{R_rel}')
print(f'R_rel should be ~identity for parallel cameras')

# Check if COLMAP reconstruction is degenerate
print(f'\ncam0 center std: {c0_centers.std(axis=0)}')
print(f'cam1 center std: {c1_centers.std(axis=0)}')

"""Compute inverse_depth_init from COLMAP calibration data."""
import sys
sys.path.insert(0, '/mnt/d/26dachuang/code/GPS_plus-main/data_process')
from colmap_read_model import read_cameras_binary, read_images_binary
import numpy as np

root = '/mnt/d/26dachuang/code/GPS_plus-main/gaussian-splatting/dataset'
camdata = read_cameras_binary(f'{root}/sparse/0/cameras.bin')
imdata = read_images_binary(f'{root}/sparse/0/images.bin')

print(f"Found {len(imdata)} images, {len(camdata)} cameras")

# Get cam0 and cam1 extrinsics (use frame 0 as reference)
extr = {}
for k, im in imdata.items():
    name = im.name
    if 'cam0' in name or 'cam1' in name:
        cam = camdata[im.camera_id]
        R = im.qvec2rotmat()
        t = im.tvec.reshape(3, 1)
        # Camera center = -R^T @ t
        center = -R.T @ t
        extr[name] = center.flatten()

# Get one cam0 and cam1 pair
cam0_centers = []
cam1_centers = []
for name, center in extr.items():
    if 'cam0' in name:
        cam0_centers.append(center)
    elif 'cam1' in name:
        cam1_centers.append(center)

if cam0_centers and cam1_centers:
    c0 = np.mean(cam0_centers, axis=0)
    c1 = np.mean(cam1_centers, axis=0)
    dist = np.linalg.norm(c1 - c0)
    inv_depth_init = 0.5 / dist
    print(f"\ncam0 mean center: {c0}")
    print(f"cam1 mean center: {c1}")
    print(f"\n=== Baseline distance: {dist:.4f} ===")
    print(f"=== inverse_depth_init = 0.5 / {dist:.4f} = {inv_depth_init:.6f} ===")

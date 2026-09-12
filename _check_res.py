from PIL import Image
import os

img_dir = '/mnt/d/26dachuang/code/GPS_plus-main/calib_scene'
f = os.path.join(img_dir, 'frame0_cam0.jpg')
img = Image.open(f)
print(f"Resolution: {img.size}")
print(f"Mode: {img.mode}")

# Also check file size
fsize = os.path.getsize(f)
print(f"File size: {fsize / 1024:.1f} KB")

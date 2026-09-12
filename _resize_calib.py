"""Resize calib_scene images for COLMAP to avoid OOM."""
from PIL import Image
import os

src_dir = '/mnt/d/26dachuang/code/GPS_plus-main/calib_scene'
dst_dir = '/mnt/d/26dachuang/code/GPS_plus-main/calib_scene_resized'
os.makedirs(dst_dir, exist_ok=True)

target_w, target_h = 1024, 683  # ~0.7 MP, much lighter

for fname in sorted(os.listdir(src_dir)):
    if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
        src = os.path.join(src_dir, fname)
        dst = os.path.join(dst_dir, fname)
        img = Image.open(src)
        w, h = img.size
        img = img.resize((target_w, target_h), Image.BICUBIC)
        img.save(dst, quality=95)
        print(f"  {fname}: {w}×{h} → {target_w}×{target_h}")

print(f"\nDone! Resized images saved to {dst_dir}")

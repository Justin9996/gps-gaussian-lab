from PIL import Image
import os
import numpy as np

def img_mean(path):
    img = Image.open(path)
    arr = np.array(img, dtype=float)
    return img.size, arr.mean()

# Check source
src = '/mnt/d/26dachuang/code/GPS_plus-main/gaussian-splatting/dataset/frame0_cam0.jpg'
sz, mean = img_mean(src)
print(f'[Source] frame0_cam0: size={sz}, mean={mean:.1f}')

# Check output
out_dir = '/mnt/d/26dachuang/code/GPS_plus-main/processed_data/test/custom_data_process/img/custom_data_s1_0000'
for f in sorted(os.listdir(out_dir))[:2]:
    sz, mean = img_mean(os.path.join(out_dir, f))
    print(f'[Output] {f}: size={sz}, mean={mean:.1f}')

# Also check some more frames
for frame_id in [29, 59]:
    src_f = f'/mnt/d/26dachuang/code/GPS_plus-main/gaussian-splatting/dataset/frame{frame_id}_cam0.jpg'
    if os.path.exists(src_f):
        sz, mean = img_mean(src_f)
        print(f'[Source] frame{frame_id}_cam0: size={sz}, mean={mean:.1f}')
    out_f = f'/mnt/d/26dachuang/code/GPS_plus-main/processed_data/test/custom_data_process/img/custom_data_s1_{frame_id:04d}'
    if os.path.exists(out_f):
        for fname in sorted(os.listdir(out_f))[:1]:
            sz, mean = img_mean(os.path.join(out_f, fname))
            print(f'[Output] custom_data_s1_{frame_id:04d}/{fname}: size={sz}, mean={mean:.1f}')
    else:
        print(f'[Output] custom_data_s1_{frame_id:04d}: NOT FOUND')

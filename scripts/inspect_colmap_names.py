import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data_process.colmap_read_model import read_images_binary

imdata = read_images_binary('gaussian-splatting/dataset/sparse/0/images.bin')
names = sorted([imdata[k].name for k in imdata])
print(f'count={len(names)}')
for n in names[:60]:
    print(n)

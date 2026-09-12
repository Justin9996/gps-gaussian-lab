import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data_process.colmap_read_model import read_cameras_binary

cams = read_cameras_binary('gaussian-splatting/dataset/sparse/0/cameras.bin')
print(f'num_cameras={len(cams)}')
for k in sorted(cams.keys()):
    c = cams[k]
    params = [float(x) for x in c.params]
    print(f'id={k} model={c.model} size=({c.width},{c.height}) params={params}')

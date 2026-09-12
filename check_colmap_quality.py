import struct
import sys
p = sys.argv[1]
with open(p + '/images.bin', 'rb') as f:
    n = struct.unpack('Q', f.read(8))[0]
    print(f'Registered images: {n}')
with open(p + '/points3D.bin', 'rb') as f:
    n = struct.unpack('Q', f.read(8))[0]
    print(f'3D points: {n}')

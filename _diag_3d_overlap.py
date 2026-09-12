"""
诊断：左右两套高斯点云在3D世界空间中是否重叠
如果不是，分离了多少 → 这就是"两个人"的根因
"""
import torch
import numpy as np
import cv2
import os
import sys
sys.path.insert(0, '.')
from lib.human_loader import load_json_to_np, stereo_depth2flow
from lib.utils import flow2depth as flow2depth_fn

# ============================================
# 1. 加载参数和图像
# ============================================
seq_root = 'processed_data/test/custom_data_process'
sample_name = 'custom_data_s1_0000'
parm = load_json_to_np(os.path.join(seq_root, 'parameter', sample_name, '0_1.json'))

extr0 = parm['extr0'].copy()
extr1 = parm['extr1'].copy()
intr0 = parm['intr0'].copy()
intr1 = parm['intr1'].copy()
Tf_x = parm['Tf_x']

print('=== 输入参数 ===')
print(f'intr0 = intr1: fx={intr0[0,0]:.1f}, cx={intr0[0,2]:.1f}, cy={intr0[1,2]:.1f}')
print(f'extr0: R={extr0[:3,:3].diagonal()} T={extr0[:3,3]}')
print(f'extr1: R={extr1[:3,:3].diagonal()} T={extr1[:3,3]}')
print(f'Tf_x = {Tf_x:.1f} = fx * baseline = {intr0[0,0]:.1f} * {abs(Tf_x)/intr0[0,0]:.2f}')
print()

# ============================================
# 2. 模拟 depth2pc：用 constant inverse_depth=0.5 反投影
# ============================================
h, w = int(2048*0.333), int(3072*0.333)  # render resolution
h, w = 680, 1024  # from the actual render output size... let me compute from params
# Actually the render uses 1024 as max side. Original is 3072x2048 (landscape).
# Scale = 1024/3072 = 0.333, so h = 2048*0.333 = 682 → 680 (divisible by 8)
# w = 3072*0.333 = 1024 → 1024
h, w = 680, 1024

# Scale intrinsics for render resolution
scale = w / 3072.0
intr0_s = intr0.copy()
intr0_s[:2] *= scale
intr1_s = intr1.copy()
intr1_s[:2] *= scale

inv_depth = 0.5  # inverse_depth_init

# Compute 3D points for both views at inverse_depth=0.5
# Simplified depth2pc (single-pixel version, no batch)
def depth2pc_simple(u, v, inv_d, intr, extr):
    """Back-project pixel (u,v) with inverse_depth inv_d to world 3D"""
    fx, fy = intr[0,0], intr[1,1]
    cx, cy = intr[0,2], intr[1,2]
    R = extr[:3, :3]
    T = extr[:3, 3:]

    x_cam = (u - cx) / (fx * inv_d)
    y_cam = (v - cy) / (fy * inv_d)
    z_cam = 1.0 / inv_d

    pt_cam = np.array([x_cam, y_cam, z_cam])
    pt_world = R.T @ pt_cam - R.T @ T.flatten()
    return pt_world

# Test: center pixel in left image
u_center, v_center = w//2, h//2  # center of rendered image
pt_left = depth2pc_simple(u_center, v_center, inv_depth, intr0_s, extr0)
pt_right = depth2pc_simple(u_center, v_center, inv_depth, intr1_s, extr1)

print('=== 中心像素 (u=512, v=340) 反投影结果 ===')
print(f'左相机: world_xyz = ({pt_left[0]:.3f}, {pt_left[1]:.3f}, {pt_left[2]:.3f})')
print(f'右相机: world_xyz = ({pt_right[0]:.3f}, {pt_right[1]:.3f}, {pt_right[2]:.3f})')
print(f'两点距离: {np.linalg.norm(pt_left - pt_right):.3f}m')
print()

# ============================================
# 3. 同一个物理点通过左右相机反投影，能否重合？
# ============================================
# 物理点 (0, 0, 2m) 在左相机正前方
world_pt = np.array([0.0, 0.0, 2.0])

# 投影到左相机
pt_cam0 = extr0[:3,:3] @ world_pt + extr0[:3,3]
u0 = intr0_s[0,0] * pt_cam0[0] / pt_cam0[2] + intr0_s[0,2]
v0 = intr0_s[1,1] * pt_cam0[1] / pt_cam0[2] + intr0_s[1,2]
print(f'物理点 (0,0,2): 左相机投影 → pixel ({u0:.1f}, {v0:.1f})')

# 投影到右相机
pt_cam1 = extr1[:3,:3] @ world_pt + extr1[:3,3]
u1 = intr1_s[0,0] * pt_cam1[0] / pt_cam1[2] + intr1_s[0,2]
v1 = intr1_s[1,1] * pt_cam1[1] / pt_cam1[2] + intr1_s[1,2]
print(f'物理点 (0,0,2): 右相机投影 → pixel ({u1:.1f}, {v1:.1f})')
print(f'视差: {u1 - u0:.1f} px')
print()

# 用投影后的像素坐标 + 正确深度 反投影
pt_left_back = depth2pc_simple(u0, v0, inv_depth, intr0_s, extr0)
pt_right_back = depth2pc_simple(u1, v1, inv_depth, intr1_s, extr1)
print(f'左相机反投影: {pt_left_back}')
print(f'右相机反投影: {pt_right_back}')
print(f'两点距离: {np.linalg.norm(pt_left_back - pt_right_back):.6f}m')
print()

# ============================================
# 4. 如果左右反投影时用了错误的像素（没考虑视差），分离多少？
# ============================================
# 关键测试：左右都用同一个像素坐标 (u=512, v=340) 反投影
# 这在"两个人都用各自图像的像素"场景下等价于：
# 左右图像中同一个像素位置对应的不是同一个物理点

# 左相机中心像素 → 物理点A
pt_A = depth2pc_simple(w//2, h//2, inv_depth, intr0_s, extr0)
# 右相机中心像素 → 物理点B
pt_B = depth2pc_simple(w//2, h//2, inv_depth, intr1_s, extr1)

print('=== 关键测试：左右相机各自中心像素反投影 ===')
print(f'左相机中心像素 ({w//2},{h//2}) → 世界点 A = ({pt_A[0]:.3f}, {pt_A[1]:.3f}, {pt_A[2]:.3f})')
print(f'右相机中心像素 ({w//2},{h//2}) → 世界点 B = ({pt_B[0]:.3f}, {pt_B[1]:.3f}, {pt_B[2]:.3f})')
print(f'A-B 距离: {np.linalg.norm(pt_A - pt_B):.3f}m')
print(f'A-B X方向偏移: {pt_A[0] - pt_B[0]:.3f}m')

# 这两个世界点投影回左相机，像素差多少？
pt_A_cam = extr0[:3,:3] @ pt_A + extr0[:3,3]
u_A = intr0_s[0,0] * pt_A_cam[0] / pt_A_cam[2] + intr0_s[0,2]
pt_B_cam = extr0[:3,:3] @ pt_B + extr0[:3,3]
u_B = intr0_s[0,0] * pt_B_cam[0] / pt_B_cam[2] + intr0_s[0,2]
print(f'从A和B分别投影回左相机: u_A={u_A:.1f}, u_B={u_B:.1f}, 屏幕差={abs(u_A-u_B):.1f}px')
print()

# ============================================
# 5. 结论
# ============================================
print('=' * 60)
print('诊断结论:')
print('=' * 60)
sep_3d = np.linalg.norm(pt_A - pt_B)
sep_px = abs(u_A - u_B)
print(f'如果左右高斯云的中心像素对应不同的3D位置，')
print(f'世界空间分离: {sep_3d:.3f}m')
print(f'屏幕空间分离: {sep_px:.0f}px (约占画面宽度的 {sep_px/w*100:.0f}%)')
print()
if sep_px > 200:
    print('→ 分离很大！这就是"两个人完全分离"的几何原因')
    print('→ 根因：左右像素(u,v)对应的不是同一个3D物理点')
    print('→ 正确做法应该用光流找到对应像素，而不是各自取相同坐标')
elif sep_px > 20:
    print('→ 分离中等，会造成可见重影')
else:
    print('→ 分离很小，几何层面应该没问题')

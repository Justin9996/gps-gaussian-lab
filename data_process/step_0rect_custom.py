"""
Step 0: COLMAP 标定 + 立体校正

基于原论文 GPS-Gaussian+ 设计:
  - 读取 COLMAP sparse/0/ 获取内参外参
  - N 台相机 → 滑动窗口工作集
  - 每工作集最左最右 → 立体校正 → 0.jpg, 1.jpg
  - 保存 orig_extr/intr 供 Slerp 使用

用法:
  python step_0rect_custom.py -t test -n 4
"""

import numpy as np
import os
from PIL import Image
import cv2
from pathlib import Path
import json
import glob
from tqdm import tqdm
import argparse
from colmap_read_model import read_cameras_binary, read_images_binary


# ============================================================
#  命名适配
# ============================================================
def parse_name(name):
    """frame123_cam0.jpg → ('123', 'cam0')"""
    stem = os.path.splitext(name)[0]
    parts = stem.split('_')
    if len(parts) < 2:
        return None, None
    frame_part = parts[0]
    cam_part = parts[-1]
    if not frame_part.startswith('frame') or not cam_part.startswith('cam'):
        return None, None
    return frame_part[len('frame'):], cam_part


# ============================================================
#  立体校正（原论文逻辑 + orig_extr/intr）
# ============================================================
def get_rectified_stereo_data(main_view_data, ref_view_data, img_sz):
    img0, intr0, extr0 = main_view_data
    img1, intr1, extr1 = ref_view_data
    W, H = img_sz[0], img_sz[1]

    r0, t0 = extr0[:3, :3], extr0[:3, 3:]
    r1, t1 = extr1[:3, :3], extr1[:3, 3:]
    inv_r0 = r0.T
    inv_t0 = -r0.T @ t0
    E0 = np.eye(4); E0[:3, :3], E0[:3, 3:] = inv_r0, inv_t0
    E1 = np.eye(4); E1[:3, :3], E1[:3, 3:] = r1, t1
    E = E1 @ E0
    R, T = E[:3, :3], E[:3, 3]

    dist0, dist1 = np.zeros(4), np.zeros(4)
    R0, R1, P0, P1, _, _, _ = cv2.stereoRectify(
        intr0, dist0, intr1, dist1, (W, H), R, T, flags=0)

    new_extr0 = R0 @ extr0
    new_intr0 = P0[:3, :3]
    new_extr1 = R1 @ extr1
    new_intr1 = P1[:3, :3]
    Tf_x = np.array(P1[0, 3])

    camera = {
        'intr0': new_intr0,
        'intr1': new_intr1,
        'extr0': new_extr0,
        'extr1': new_extr1,
        'Tf_x': Tf_x,
        'orig_extr0': extr0.copy(),
        'orig_extr1': extr1.copy(),
        'orig_intr0': intr0.copy(),
        'orig_intr1': intr1.copy(),
    }

    rect_mat0_x, rect_mat0_y = cv2.initUndistortRectifyMap(
        intr0, dist0, R0, P0, (W, H), cv2.CV_32FC1)
    rect_mat1_x, rect_mat1_y = cv2.initUndistortRectifyMap(
        intr1, dist1, R1, P1, (W, H), cv2.CV_32FC1)

    new_img0 = cv2.remap(img0, rect_mat0_x, rect_mat0_y, cv2.INTER_LINEAR)
    new_img1 = cv2.remap(img1, rect_mat1_x, rect_mat1_y, cv2.INTER_LINEAR)
    mask0 = cv2.remap(np.ones_like(img0) * 255, rect_mat0_x, rect_mat0_y, cv2.INTER_LINEAR)
    mask1 = cv2.remap(np.ones_like(img1) * 255, rect_mat1_x, rect_mat1_y, cv2.INTER_LINEAR)

    return {
        'img0': new_img0, 'mask0': mask0,
        'img1': new_img1, 'mask1': mask1,
        'camera': camera,
    }


# ============================================================
#  数据加载
# ============================================================
def load_data(cam_name, t, f_extend):
    path = os.path.join(ori_dir, f'frame{int(t)}_{cam_name}.{f_extend}')
    return cv2.imread(path)


# ============================================================
#  读 COLMAP 标定（原论文逻辑 + 命名适配）
# ============================================================
def load_cam_param(root_path):
    camerasfile = os.path.join(root_path, 'sparse/0/cameras.bin')
    imagesfile = os.path.join(root_path, 'sparse/0/images.bin')

    if not os.path.exists(camerasfile) or not os.path.exists(imagesfile):
        raise FileNotFoundError(
            f'COLMAP sparse/0 not found at {root_path}.\n'
            'Run COLMAP calibration first, then copy sparse/ to the dataset dir.'
        )

    camdata = read_cameras_binary(camerasfile)
    imdata = read_images_binary(imagesfile)

    # 共享内参（原论文：取第一台相机参数）
    cam = camdata[list(camdata.keys())[0]]
    h, w, f = cam.height, cam.width, cam.params[0]
    intr = np.eye(3)
    intr[0, 0], intr[1, 1] = f, f
    intr[0, -1], intr[1, -1] = w / 2, h / 2

    # 匹配 COLMAP 记录到 frameX_camY 命名
    records = []
    for k in imdata:
        im = imdata[k]
        frame_id, cam_name = parse_name(im.name)
        if frame_id is None:
            continue
        R = im.qvec2rotmat()
        t = im.tvec.reshape([3, 1])
        extr = np.zeros((3, 4)); extr[:3, :3] = R; extr[:3, 3:] = t
        # 世界坐标（用于确定左→右顺序）
        pos = (-R.T @ t).flatten()
        records.append({
            'frame_id': int(frame_id), 'cam_name': cam_name,
            'extr': extr, 'pos_x': pos[0],
        })

    if len(records) == 0:
        raise RuntimeError('No COLMAP images matched frameX_camY format.')

    # 按 X 坐标排序 → 物理左→右顺序（而非字母序）
    cam_names_by_x = sorted(
        set((r['cam_name'], r['pos_x']) for r in records),
        key=lambda x: x[1]
    )
    cam_names = [c[0] for c in cam_names_by_x]
    print(f'Detected {len(cam_names)} cameras (left→right by X): {cam_names}')

    # 取第一帧的位姿作为参考
    ref_frame = min(r['frame_id'] for r in records)
    extr_by_cam = {}
    for r in records:
        if r['frame_id'] == ref_frame:
            extr_by_cam[r['cam_name']] = r['extr']

    if len(extr_by_cam) < 2:
        raise RuntimeError(f'Need >= 2 cameras, got {len(extr_by_cam)}.')

    return intr, cam_names, extr_by_cam, (w, h)


def save_np_to_json(parm, save_name):
    for key in parm:
        parm[key] = np.asarray(parm[key]).tolist()
    with open(save_name, 'w') as f:
        json.dump(parm, f, indent=1)


if __name__ == '__main__':
    data_root = '/mnt/d/26dachuang/code/GPS_plus-main/gaussian-splatting/dataset'
    processed_data_root = '/mnt/d/26dachuang/code/GPS_plus-main/processed_data/'

    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--trainval', type=str, required=True,
                        help='train, val, or test')
    parser.add_argument('-n', '--setsize', type=int, default=4,
                        help='cameras per work set (default 4)')
    parser.add_argument('--baseline', type=float, default=0.0,
                        help='physical baseline (m) for scaling COLMAP extrinsics. '
                             '0 = use COLMAP scale as-is')
    arg = parser.parse_args()

    ori_dir = data_root
    processed_data_root += arg.trainval
    s_set = arg.setsize

    intr, cam_names, extr_by_cam, img_size = load_cam_param(ori_dir)

    # 扫描所有帧
    frame_ids = set()
    file_extension = None
    for f in os.listdir(ori_dir):
        if f[-3:] not in ('jpg', 'png', 'peg'):
            continue
        fid, _ = parse_name(f)
        if fid is not None:
            frame_ids.add(int(fid))
        if file_extension is None:
            file_extension = f[-3:]
    used_time_id_list = sorted(frame_ids)

    # 数据集划分
    total = len(used_time_id_list)
    if arg.trainval == 'train':
        used_time_id_list = used_time_id_list[:(-total // 8)]
    elif arg.trainval == 'val':
        used_time_id_list = used_time_id_list[(-total // 8):]
    elif arg.trainval == 'test':
        processed_data_root = os.path.join(processed_data_root, 'custom_data_process')
        pass
    else:
        raise ValueError(arg.trainval)

    # 工作集（原论文滑动窗口）
    n_set = (len(cam_names) - 1) // (s_set - 1)
    if n_set < 1:
        raise RuntimeError(f'Need >= {s_set} cameras for one work set, got {len(cam_names)}.')
    cam_id_list_s = []
    for set_i in range(n_set):
        cam_id_list_s.append([set_i * (s_set - 1), (set_i + 1) * (s_set - 1)])

    # 尺度修正：COLMAP 固定相机无法确定绝对尺度 → 用物理基线缩放
    # 取最左最右的 COLMAP 跨度，与物理总基线比较，统一缩放一次
    m_cam_full = cam_names[0]
    r_cam_full = cam_names[-1]
    p0 = -extr_by_cam[m_cam_full][:3,:3].T @ extr_by_cam[m_cam_full][:3,3:]
    p1 = -extr_by_cam[r_cam_full][:3,:3].T @ extr_by_cam[r_cam_full][:3,3:]
    colmap_full_span = np.linalg.norm(p0 - p1)
    if arg.baseline > 0:
        scale = arg.baseline / colmap_full_span
        for c in cam_names:
            extr_by_cam[c][:3, 3:] *= scale
        print(f'Baseline: COLMAP {colmap_full_span:.3f}m → scaled to {arg.baseline:.3f}m (×{scale:.4f})')
    else:
        print(f'Baseline: COLMAP {colmap_full_span:.3f}m (no --baseline, using COLMAP scale)')

    # 输出目录
    for d in ['img', 'mask', 'parameter']:
        Path(os.path.join(processed_data_root, d)).mkdir(exist_ok=True, parents=True)

    for set_i, cam_id_list in enumerate(cam_id_list_s):
        scene_n = f's{set_i + 1}'
        m_cam = cam_names[cam_id_list[0]]
        r_cam = cam_names[cam_id_list[1]]

        for t in tqdm(used_time_id_list, desc=f'Scene {scene_n}'):
            sample_name = f'{scene_n}_{int(t):04d}'
            t_dir = os.path.join(processed_data_root, 'img', sample_name)
            t_par_dir = os.path.join(processed_data_root, 'parameter', sample_name)
            t_msk_dir = os.path.join(processed_data_root, 'mask', sample_name)
            for d in [t_dir, t_par_dir, t_msk_dir]:
                os.makedirs(d, exist_ok=True)

            mimg = load_data(m_cam, t, file_extension)
            rimg = load_data(r_cam, t, file_extension)
            if mimg is None or rimg is None:
                continue

            mview = mimg, intr.copy(), extr_by_cam[m_cam].copy()
            rview = rimg, intr.copy(), extr_by_cam[r_cam].copy()
            rect = get_rectified_stereo_data(mview, rview, img_size)

            cv2.imwrite(os.path.join(t_dir, '0.jpg'), rect['img0'].astype(np.uint8))
            cv2.imwrite(os.path.join(t_dir, '1.jpg'), rect['img1'].astype(np.uint8))
            cv2.imwrite(os.path.join(t_msk_dir, '0.jpg'), rect['mask0'].astype(np.uint8))
            cv2.imwrite(os.path.join(t_msk_dir, '1.jpg'), rect['mask1'].astype(np.uint8))
            save_np_to_json(rect['camera'], os.path.join(t_par_dir, '0_1.json'))

        # 基线提示
        e0, e1 = extr_by_cam[m_cam], extr_by_cam[r_cam]
        p0 = -e0[:3, :3].T @ e0[:3, 3:]
        p1 = -e1[:3, :3].T @ e1[:3, 3:]
        dist = np.linalg.norm(p0 - p1)
        print(f'  Set {set_i + 1}: baseline = {dist:.3f}m  →  inverse_depth_init ≈ {1.0 / 2.0:.2f} (1÷拍摄距离m)')

"""
Step 1: 保存工作集中间相机的新视角图像 + 源相机原始图

原论文数据流:
  Step 0 → 校正最左最右 → 0.jpg (校正左), 1.jpg (校正右)
  Step 1 → 保存工作集剩余数据:

    中间相机  → 2.jpg, 3.jpg    训练监督 (novel view GT)
    源相机    → 4.jpg, 5.jpg    原始未校正图 (评估用)

用法:
  python step_1_custom.py -t test -n 4
"""

import os
import cv2
from tqdm import tqdm
from pathlib import Path
import numpy as np
import argparse
from step_0rect_custom import load_cam_param, parse_name


if __name__ == '__main__':
    data_root = '/mnt/d/26dachuang/code/GPS_plus-main/gaussian-splatting/dataset'
    processed_data_root = '/mnt/d/26dachuang/code/GPS_plus-main/processed_data/'

    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--trainval', type=str, required=True,
                        help='train, val, or test')
    parser.add_argument('-n', '--setsize', type=int, default=4,
                        help='cameras per work set (default 4)')
    arg = parser.parse_args()

    ori_dir = data_root
    processed_data_root += arg.trainval
    s_set = arg.setsize

    intr, cam_names, extr_by_cam, img_size = load_cam_param(ori_dir)

    Path(processed_data_root).mkdir(exist_ok=True, parents=True)

    # 扫描帧
    frame_ids = set()
    file_extension = None
    for f in os.listdir(ori_dir):
        if f[-3:] not in ('jpg', 'png', 'jpeg'):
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

    for d in ['img', 'parameter']:
        Path(os.path.join(processed_data_root, d)).mkdir(exist_ok=True, parents=True)

    # 工作集（与 step_0 一致）
    n_set = (len(cam_names) - 1) // (s_set - 1)
    if n_set < 1:
        raise RuntimeError(f'Need >= {s_set} cameras for a work set, got {len(cam_names)}.')

    cam_id_list_s = []
    for set_i in range(n_set):
        # 中间相机 (novel views) + 两端相机 (original source)
        middle = list(range(set_i * (s_set - 1) + 1, (set_i + 1) * (s_set - 1)))
        source = [set_i * (s_set - 1), (set_i + 1) * (s_set - 1)]
        cam_id_list_s.append(middle + source)

    for set_i, cam_id_list in enumerate(cam_id_list_s):
        scene_n = f's{set_i + 1}'

        for cam_i, cam_idx in enumerate(cam_id_list):
            cam_name = cam_names[cam_idx]

            for t in tqdm(used_time_id_list, desc=f's{scene_n} cam{cam_idx}'):
                sample_name = f'{scene_n}_{int(t):04d}'

                img_dir = os.path.join(processed_data_root, 'img', sample_name)
                par_dir = os.path.join(processed_data_root, 'parameter', sample_name)
                os.makedirs(img_dir, exist_ok=True)
                os.makedirs(par_dir, exist_ok=True)

                # 保存相机参数 (cam_i+2 对应 2.jpg, 3.jpg, ...)
                np.save(os.path.join(par_dir, f'{cam_i + 2}_extrinsic.npy'), extr_by_cam[cam_name])
                np.save(os.path.join(par_dir, f'{cam_i + 2}_intrinsic.npy'), intr.copy())

                # 原始图像
                img_path = os.path.join(ori_dir, f'frame{int(t)}_{cam_name}.{file_extension}')
                img = cv2.imread(img_path)
                if img is None:
                    continue
                cv2.imwrite(os.path.join(img_dir, f'{cam_i + 2}.jpg'), img)

    print('\nPer-sample output:')
    print('  0.jpg, 1.jpg  ← Step 0 rectified source pair')
    print('  2.jpg, 3.jpg  ← Step 1 novel views (supervision)')
    print('  4.jpg, 5.jpg  ← Step 1 original source views')

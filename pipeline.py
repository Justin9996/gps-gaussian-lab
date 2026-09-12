#!/usr/bin/env python3
"""
GPS-Gaussian+ 一键处理管线 (One-Click Pipeline)
================================================
从双目相机采集的原始图像到自由视角渲染视频。

用法 (Usage):
    # 在 WSL 中运行 (假设在 GPS_plus-main 目录下):
    python pipeline.py --input ../captured_data/my_capture --name my_scene

    # 如果只用现有的 processed_data 做插值:
    python pipeline.py --skip-rectify --input-name example_data

工作流程 (Pipeline):
    1. 双目校正 (Stereo Rectification)  → processed_data/test/{name}_process/
    2. 自由视角插值 (View Interpolation) → experiments/gps_plus/show_free_{name}/
    3. 合成视频 (Video Synthesis)        → experiments/gps_plus/{name}_output.mp4
"""

import argparse
import os
import sys
import subprocess
import shutil
from pathlib import Path
import json
import numpy as np
import cv2
from tqdm import tqdm


# ============================================================
# 步骤 1: 双目校正 (Stereo Rectification)
# ============================================================

def get_rectified_stereo_data(main_view_data, ref_view_data, img_sz):
    """对双目图像进行立体校正"""
    img0, intr0, extr0 = main_view_data
    img1, intr1, extr1 = ref_view_data
    W, H = img_sz[0], img_sz[1]
    r0, t0 = extr0[:3, :3], extr0[:3, 3:]
    r1, t1 = extr1[:3, :3], extr1[:3, 3:]
    inv_r0 = r0.T
    inv_t0 = -r0.T @ t0
    E0 = np.eye(4)
    E0[:3, :3], E0[:3, 3:] = inv_r0, inv_t0
    E1 = np.eye(4)
    E1[:3, :3], E1[:3, 3:] = r1, t1
    E = E1 @ E0
    R, T = E[:3, :3], E[:3, 3]
    dist0, dist1 = np.zeros(4), np.zeros(4)

    R0, R1, P0, P1, _, _, _ = cv2.stereoRectify(intr0, dist0, intr1, dist1, (W, H), R, T, flags=0)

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
    }

    mask0 = np.ones_like(img0) * 255
    mask1 = np.ones_like(img1) * 255
    rectify_mat0_x, rectify_mat0_y = cv2.initUndistortRectifyMap(intr0, dist0, R0, P0, (W, H), cv2.CV_32FC1)
    new_img0 = cv2.remap(img0, rectify_mat0_x, rectify_mat0_y, cv2.INTER_LINEAR)
    new_mask0 = cv2.remap(mask0, rectify_mat0_x, rectify_mat0_y, cv2.INTER_LINEAR)
    rectify_mat1_x, rectify_mat1_y = cv2.initUndistortRectifyMap(intr1, dist1, R1, P1, (W, H), cv2.CV_32FC1)
    new_img1 = cv2.remap(img1, rectify_mat1_x, rectify_mat1_y, cv2.INTER_LINEAR)
    new_mask1 = cv2.remap(mask1, rectify_mat1_x, rectify_mat1_y, cv2.INTER_LINEAR)

    return {
        'img0': new_img0,
        'mask0': new_mask0,
        'img1': new_img1,
        'mask1': new_mask1,
        'camera': camera,
    }


def get_rectified_stereo_data_uncalibrated(img0, img1):
    """无标定情况下的双目校正（基于特征匹配）"""
    h, w = img0.shape[:2]
    gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(5000)
    kp0, des0 = orb.detectAndCompute(gray0, None)
    kp1, des1 = orb.detectAndCompute(gray1, None)

    H0 = np.eye(3, dtype=float)
    H1 = np.eye(3, dtype=float)
    ok = False

    if des0 is not None and des1 is not None:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        knn = matcher.knnMatch(des0, des1, k=2)
        good = [m for m, n in knn if m.distance < 0.75 * n.distance]
        if len(good) >= 30:
            pts0 = np.float32([kp0[m.queryIdx].pt for m in good])
            pts1 = np.float32([kp0[m.trainIdx].pt for m in good])
            F, inlier_mask = cv2.findFundamentalMat(pts0, pts1, cv2.FM_RANSAC, 1.5, 0.999)
            if F is not None and inlier_mask is not None:
                inliers = inlier_mask.ravel().astype(bool)
                pts0_i = pts0[inliers]
                pts1_i = pts1[inliers]
                if len(pts0_i) >= 15:
                    ok, H0_tmp, H1_tmp = cv2.stereoRectifyUncalibrated(pts0_i, pts1_i, F, (w, h))
                    if ok:
                        H0 = H0_tmp
                        H1 = H1_tmp

    rect0 = cv2.warpPerspective(img0, H0, (w, h))
    rect1 = cv2.warpPerspective(img1, H1, (w, h))

    if float((rect0 > 5).mean()) < 0.01 or float((rect1 > 5).mean()) < 0.01:
        rect0 = img0.copy()
        rect1 = img1.copy()

    mask0 = np.ones_like(rect0) * 255
    mask1 = np.ones_like(rect1) * 255

    f = 0.9 * max(w, h)
    intr = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)
    extr0 = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)
    extr1 = np.concatenate([np.eye(3), np.array([[-0.1], [0.0], [0.0]])], axis=1)

    camera = {
        'intr0': intr.copy(),
        'intr1': intr.copy(),
        'extr0': extr0,
        'extr1': extr1,
        'Tf_x': np.array(-f * 0.1),
    }
    return {
        'img0': rect0,
        'mask0': mask0,
        'img1': rect1,
        'mask1': mask1,
        'camera': camera,
    }


def save_json(parm, save_name):
    """保存相机参数为 JSON"""
    for key in parm.keys():
        parm[key] = parm[key].tolist()
    with open(save_name, 'w') as f:
        json.dump(parm, f, indent=1)


def estimate_stereo_from_capture(capture_dir, frame_ids):
    """从采集的帧中估算立体标定参数"""
    if len(frame_ids) == 0:
        raise RuntimeError('没有找到配对的双目帧')

    t0 = frame_ids[0]
    img0 = cv2.imread(os.path.join(capture_dir, f'frame{t0:04d}_cam0.jpg'))
    img1 = cv2.imread(os.path.join(capture_dir, f'frame{t0:04d}_cam1.jpg'))
    if img0 is None or img1 is None:
        raise RuntimeError(f'无法读取首帧: frame{t0:04d}')

    h, w = img0.shape[:2]
    max_dim = float(max(w, h))

    # 从多帧采样估算稳健的标定
    sample_n = min(30, len(frame_ids))
    sample_idx = np.linspace(0, len(frame_ids) - 1, sample_n).astype(int).tolist()
    sample_frames = [frame_ids[i] for i in sample_idx]

    observations = []
    for t in sample_frames:
        i0 = cv2.imread(os.path.join(capture_dir, f'frame{t:04d}_cam0.jpg'))
        i1 = cv2.imread(os.path.join(capture_dir, f'frame{t:04d}_cam1.jpg'))
        if i0 is None or i1 is None:
            continue

        g0 = cv2.cvtColor(i0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(i1, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(5000)
        kp0, des0 = orb.detectAndCompute(g0, None)
        kp1, des1 = orb.detectAndCompute(g1, None)
        if des0 is None or des1 is None:
            continue

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        knn = matcher.knnMatch(des0, des1, k=2)
        good = [m for m, n in knn if m.distance < 0.75 * n.distance]
        if len(good) < 40:
            continue
        pts0 = np.float32([kp0[m.queryIdx].pt for m in good])
        pts1 = np.float32([kp1[m.trainIdx].pt for m in good])
        observations.append((t, i0, i1, pts0, pts1))

    if len(observations) == 0:
        raise RuntimeError('无法找到足够的匹配点对进行标定估算')

    focal_scales = [0.6, 0.75, 0.9, 1.05, 1.2]
    best = None

    for s in focal_scales:
        f_guess = s * max_dim
        K = np.array([[f_guess, 0.0, w / 2.0], [0.0, f_guess, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)

        for t, i0, i1, pts0, pts1 in observations:
            E, inlier_mask = cv2.findEssentialMat(pts0, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
            if E is None:
                continue
            p0, p1 = pts0, pts1
            if inlier_mask is not None:
                inliers = inlier_mask.ravel().astype(bool)
                p0 = pts0[inliers]
                p1 = pts1[inliers]
            if len(p0) < 20:
                continue

            _, R, T, _ = cv2.recoverPose(E, p0, p1, K)
            T = T / (np.linalg.norm(T) + 1e-8) * 0.1

            eval_scores = []
            extr0 = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)
            extr1 = np.concatenate([R, T], axis=1)
            for _, ie0, ie1, _, _ in observations:
                rect = get_rectified_stereo_data((ie0, K, extr0), (ie1, K, extr1), (w, h))
                g0_r = cv2.cvtColor(rect['img0'], cv2.COLOR_BGR2GRAY)
                g1_r = cv2.cvtColor(rect['img1'], cv2.COLOR_BGR2GRAY)
                orb2 = cv2.ORB_create(2000)
                kp0_r, des0_r = orb2.detectAndCompute(g0_r, None)
                kp1_r, des1_r = orb2.detectAndCompute(g1_r, None)
                if des0_r is not None and des1_r is not None:
                    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                    matches = bf.match(des0_r, des1_r)
                    if len(matches) >= 10:
                        dy = [abs(kp0_r[m.queryIdx].pt[1] - kp1_r[m.trainIdx].pt[1])
                              for m in sorted(matches, key=lambda x: x.distance)[:300]
                              if abs(kp0_r[m.queryIdx].pt[0] - kp1_r[m.trainIdx].pt[0]) < 600]
                        if dy:
                            eval_scores.append(float(np.median(dy)))

            if len(eval_scores) < max(5, len(observations) // 4):
                continue

            score = float(np.median(eval_scores))
            if best is None or score < best['score']:
                best = {'score': score, 'K': K.copy(), 'R': R.copy(), 'T': T.copy()}

    if best is None:
        raise RuntimeError('无法估算稳健的双目标定参数')

    print(f'  估算焦距比例: {best["K"][0,0]/max_dim:.2f}, 中位垂直视差: {best["score"]:.3f}px')
    K = best['K']
    R = best['R']
    T = best['T']
    extr0 = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)
    extr1 = np.concatenate([R, T], axis=1)
    return {'cam0': K.copy(), 'cam1': K.copy()}, {'cam0': extr0, 'cam1': extr1}, (w, h)


def run_rectify(capture_dir, output_dir, seq_name):
    """执行双目校正，生成 GPS-Gaussian+ 所需的数据格式"""
    print('\n' + '=' * 60)
    print('步骤 1/3: 双目校正 (Stereo Rectification)')
    print('=' * 60)

    # 找到所有配对帧
    cam0_files = sorted(Path(capture_dir).glob('frame*_cam0.jpg'))
    frame_ids = []
    for f0 in cam0_files:
        fid = int(f0.stem.split('_')[0].replace('frame', ''))
        f1 = Path(capture_dir) / f'frame{fid:04d}_cam1.jpg'
        if f1.exists():
            frame_ids.append(fid)
    frame_ids = sorted(frame_ids)

    if len(frame_ids) == 0:
        raise RuntimeError(f'在 {capture_dir} 中未找到配对的双目图像')

    print(f'  找到 {len(frame_ids)} 对双目帧')

    # 估算或加载标定参数
    calib_path = Path(capture_dir) / 'calibration.json'
    use_calibrated = calib_path.exists()

    if use_calibrated:
        print(f'  使用已有标定文件: {calib_path}')
        with open(calib_path, 'r') as f:
            calib = json.load(f)
        intr_by_cam = {
            'cam0': np.array(calib['cam0']['K'], dtype=float).reshape(3, 3),
            'cam1': np.array(calib['cam1']['K'], dtype=float).reshape(3, 3),
        }
        extr_by_cam = {
            'cam0': np.array(calib['cam0']['extr'], dtype=float).reshape(3, 4),
            'cam1': np.array(calib['cam1']['extr'], dtype=float).reshape(3, 4),
        }
        img_size_from_calib = calib.get('img_size', None)
        if img_size_from_calib:
            img_size = tuple(img_size_from_calib)
        else:
            img0 = cv2.imread(str(Path(capture_dir) / f'frame{frame_ids[0]:04d}_cam0.jpg'))
            img_size = (img0.shape[1], img0.shape[0])
    else:
        print('  未找到标定文件，正在进行自动标定估算...')
        intr_by_cam, extr_by_cam, img_size = estimate_stereo_from_capture(capture_dir, frame_ids)

        # 保存估算的标定参数
        calib_save = {
            'cam0': {'K': intr_by_cam['cam0'].tolist(), 'extr': extr_by_cam['cam0'].tolist()},
            'cam1': {'K': intr_by_cam['cam1'].tolist(), 'extr': extr_by_cam['cam1'].tolist()},
            'img_size': list(img_size),
        }
        with open(calib_path, 'w') as f:
            json.dump(calib_save, f, indent=2)
        print(f'  标定参数已保存至: {calib_path}')

    # 创建输出目录
    img_dir = Path(output_dir) / 'img'
    msk_dir = Path(output_dir) / 'mask'
    par_dir = Path(output_dir) / 'parameter'
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    par_dir.mkdir(parents=True, exist_ok=True)

    # 处理每一帧
    w, h = img_size
    kept = 0
    for t in tqdm(frame_ids, desc='  双目校正'):
        sample_name = f'{seq_name}_s1_{t:04d}'

        mimg = cv2.imread(str(Path(capture_dir) / f'frame{t:04d}_cam0.jpg'))
        rimg = cv2.imread(str(Path(capture_dir) / f'frame{t:04d}_cam1.jpg'))
        if mimg is None or rimg is None:
            continue

        mview = (mimg, intr_by_cam['cam0'].copy(), extr_by_cam['cam0'].copy())
        rview = (rimg, intr_by_cam['cam1'].copy(), extr_by_cam['cam1'].copy())
        rect_data = get_rectified_stereo_data(mview, rview, img_size)

        t_dir = img_dir / sample_name
        t_par_dir = par_dir / sample_name
        t_msk_dir = msk_dir / sample_name
        t_dir.mkdir(exist_ok=True)
        t_par_dir.mkdir(exist_ok=True)
        t_msk_dir.mkdir(exist_ok=True)

        cv2.imwrite(str(t_dir / '0.jpg'), rect_data['img0'].astype(np.uint8))
        cv2.imwrite(str(t_dir / '1.jpg'), rect_data['img1'].astype(np.uint8))
        cv2.imwrite(str(t_msk_dir / '0.jpg'), rect_data['mask0'].astype(np.uint8))
        cv2.imwrite(str(t_msk_dir / '1.jpg'), rect_data['mask1'].astype(np.uint8))

        save_json(rect_data['camera'], str(t_par_dir / '0_1.json'))
        kept += 1

    print(f'  校正完成: 保留 {kept}/{len(frame_ids)} 帧')

    # 输出基线信息
    extr0 = extr_by_cam['cam0']
    extr1 = extr_by_cam['cam1']
    pos0 = -extr0[:3, :3].T @ extr0[:3, 3:]
    pos1 = -extr1[:3, :3].T @ extr1[:3, 3:]
    dist = np.linalg.norm(pos0 - pos1)
    print(f'  估算双目基线距离: {dist:.3f} (建议 inverse_depth_init ≈ {0.5/dist:.1f})')
    return kept


# ============================================================
# 步骤 2: 自由视角插值 (View Interpolation)
# ============================================================

def run_interpolation(seq_name, loop_num=30, max_frames=300):
    """运行 run_interpolation.py 生成新视角"""
    print('\n' + '=' * 60)
    print('步骤 2/3: 自由视角插值 (View Interpolation)')
    print('=' * 60)

    cmd = [
        sys.executable, 'run_interpolation.py',
        '-i', seq_name,
        '--loop-num', str(loop_num),
        '--max-frames', str(max_frames),
        '--start-frame', '0',
        '--crop', str(20),
        '--smooth', 'pingpong',
    ]
    print(f'  执行: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print('  警告: run_interpolation.py 返回非零退出码，请检查上方日志')
    else:
        print('  插值完成')


# ============================================================
# 步骤 3: 合成视频 (Video Synthesis)
# ============================================================

def make_video(seq_name, fps=30, crf=18):
    """用 ffmpeg 将帧合成为 MP4 视频"""
    print('\n' + '=' * 60)
    print('步骤 3/3: 合成视频 (Video Synthesis)')
    print('=' * 60)

    frame_dir = Path(f'experiments/gps_plus/show_free_{seq_name}')
    output_video = Path(f'experiments/gps_plus/{seq_name}_output.mp4')
    output_video.parent.mkdir(parents=True, exist_ok=True)

    jpg_files = sorted(frame_dir.glob('*.jpg'))
    if len(jpg_files) == 0:
        print(f'  错误: 在 {frame_dir} 中未找到渲染帧')
        return

    print(f'  找到 {len(jpg_files)} 帧')

    # 使用 ffmpeg 合成视频
    cmd = [
        'ffmpeg', '-y',
        '-framerate', str(fps),
        '-pattern_type', 'glob',
        '-i', str(frame_dir / '*.jpg'),
        '-c:v', 'libx264',
        '-crf', str(crf),
        '-pix_fmt', 'yuv420p',
        '-preset', 'medium',
        str(output_video),
    ]

    # Windows 上 ffmpeg glob 模式可能不同，改用 concat
    list_file = frame_dir / 'file_list.txt'
    with open(list_file, 'w') as f:
        for jpg in jpg_files:
            f.write(f"file '{jpg.absolute().as_posix()}'\n")

    cmd2 = [
        'ffmpeg', '-y',
        '-f', 'concat',
        '-safe', '0',
        '-i', str(list_file),
        '-framerate', str(fps),
        '-c:v', 'libx264',
        '-crf', str(crf),
        '-pix_fmt', 'yuv420p',
        '-preset', 'medium',
        str(output_video),
    ]

    print(f'  执行 ffmpeg ...')
    try:
        result = subprocess.run(cmd2, capture_output=True, text=True)
        if result.returncode == 0:
            print(f'  视频已生成: {output_video.absolute()}')
            # 清理临时文件
            list_file.unlink(missing_ok=True)
        else:
            print(f'  ffmpeg 错误:\n{result.stderr[:500]}')
            # 回退尝试简单方式
            print('  回退尝试简单方式...')
            first_frame = jpg_files[0]
            fallback_cmd = [
                'ffmpeg', '-y',
                '-framerate', str(fps),
                '-i', str(frame_dir / '%03d.jpg'),
                '-c:v', 'libx264',
                '-crf', str(crf),
                '-pix_fmt', 'yuv420p',
                str(output_video),
            ]
            subprocess.run(fallback_cmd)
            print(f'  视频已生成: {output_video.absolute()}')
    except FileNotFoundError:
        print('  错误: 未找到 ffmpeg，请安装 ffmpeg')
        print('    Ubuntu: sudo apt install ffmpeg')
        print('    Conda:  conda install -c conda-forge ffmpeg')

    return output_video


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='GPS-Gaussian+ 一键处理管线')
    parser.add_argument('--input', type=str, default='../captured_data/my_capture',
                        help='采集的原始双目图像目录')
    parser.add_argument('--name', type=str, default='my_scene',
                        help='场景名称 (用于输出命名)')
    parser.add_argument('--skip-rectify', action='store_true',
                        help='跳过双目校正 (使用已有的 processed_data)')
    parser.add_argument('--input-name', type=str, default='example_data',
                        help='当 --skip-rectify 时，processed_data/test/ 下的序列名')
    parser.add_argument('--loop-num', type=int, default=30,
                        help='两个源视角之间的插值帧数 (默认 30)')
    parser.add_argument('--max-frames', type=int, default=300,
                        help='最大输出帧数')
    parser.add_argument('--fps', type=int, default=30,
                        help='输出视频帧率')
    parser.add_argument('--crf', type=int, default=18,
                        help='视频质量 (越小越好, 18-23 推荐)')
    arg = parser.parse_args()

    print('=' * 60)
    print('  GPS-Gaussian+ 一键处理管线')
    print('=' * 60)

    if arg.skip_rectify:
        seq_name = arg.input_name
        print(f'  模式: 跳过校正, 使用已有数据: {seq_name}')
    else:
        capture_dir = Path(arg.input)
        if not capture_dir.exists():
            print(f'错误: 采集目录不存在: {capture_dir}')
            sys.exit(1)

        seq_name = arg.name
        output_dir = Path('processed_data/test') / f'{seq_name}_process'

        # 步骤 1: 校正
        n_frames = run_rectify(str(capture_dir), str(output_dir), seq_name)
        if n_frames == 0:
            print('错误: 校正后无有效帧')
            sys.exit(1)

    # 步骤 2: 插值
    run_interpolation(seq_name, loop_num=arg.loop_num, max_frames=arg.max_frames)

    # 步骤 3: 合成视频
    video_path = make_video(seq_name, fps=arg.fps, crf=arg.crf)

    print('\n' + '=' * 60)
    print('  全部完成!')
    if video_path:
        print(f'  输出视频: {video_path.absolute()}')
    print(f'  渲染帧目录: experiments/gps_plus/show_free_{seq_name}/')
    print('=' * 60)


if __name__ == '__main__':
    main()

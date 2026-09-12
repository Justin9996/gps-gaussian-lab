#!/usr/bin/env python3
"""
双目相机采集脚本 (Stereo Camera Capture)
==============================================
用法 (Usage):
    python capture.py --cam0 0 --cam1 1 --save-dir ../captured_data/my_capture

    如果只有一个双目相机（左右拼接为一张图），使用:
    python capture.py --single-stereo 0 --save-dir ../captured_data/my_capture

按键说明 (Controls):
    r / Space  - 开始/停止录制
    q / Esc    - 退出程序
"""

import cv2
import os
import argparse
import time
from pathlib import Path
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description='双目相机采集')
    parser.add_argument('--cam0', type=int, default=0, help='左相机 ID（默认为 0）')
    parser.add_argument('--cam1', type=int, default=1, help='右相机 ID（默认为 1）')
    parser.add_argument('--single-stereo', type=int, default=None,
                        help='如果只有一个双目拼接相机，指定其 ID（如 0），会自动分割左右')
    parser.add_argument('--save-dir', type=str, default='../captured_data/my_capture',
                        help='保存目录')
    parser.add_argument('--width', type=int, default=1280, help='采集分辨率宽度')
    parser.add_argument('--height', type=int, default=720, help='采集分辨率高度')
    parser.add_argument('--fps', type=int, default=30, help='录制帧率')
    arg = parser.parse_args()

    save_root = Path(arg.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)

    # 打开相机
    if arg.single_stereo is not None:
        # 单相机双目拼接模式：一个相机拍左右拼接图
        cap = cv2.VideoCapture(arg.single_stereo)
        if not cap.isOpened():
            print(f'错误: 无法打开相机 {arg.single_stereo}')
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, arg.width * 2)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, arg.height)
        cap.set(cv2.CAP_PROP_FPS, arg.fps)
        dual_cap_mode = False
        cap0, cap1 = cap, None
    else:
        # 双独立相机模式
        cap0 = cv2.VideoCapture(arg.cam0)
        cap1 = cv2.VideoCapture(arg.cam1)
        cap0.set(cv2.CAP_PROP_FRAME_WIDTH, arg.width)
        cap0.set(cv2.CAP_PROP_FRAME_HEIGHT, arg.height)
        cap0.set(cv2.CAP_PROP_FPS, arg.fps)
        cap1.set(cv2.CAP_PROP_FRAME_WIDTH, arg.width)
        cap1.set(cv2.CAP_PROP_FRAME_HEIGHT, arg.height)
        cap1.set(cv2.CAP_PROP_FPS, arg.fps)
        if not cap0.isOpened():
            print(f'错误: 无法打开左相机 {arg.cam0}')
            return
        if not cap1.isOpened():
            print(f'错误: 无法打开右相机 {arg.cam1}')
            return
        dual_cap_mode = True

    actual_w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'相机已打开, 分辨率: {actual_w}x{actual_h}')
    if arg.single_stereo is not None:
        print(f'单相机双目模式: 将 {actual_w}x{actual_h} 分割为左右各 {actual_w//2}x{actual_h}')

    # 状态
    recording = False
    frame_idx = 0
    saved_count = 0

    # 信息显示
    info_text = 'RECORDING' if recording else 'STANDBY'
    fps_display = 0.0
    last_tick = time.time()
    tick_counter = 0

    print('\n' + '=' * 60)
    print('  双目相机采集程序')
    print('  按 r 或 空格 开始/停止录制')
    print('  按 q 或 Esc    退出')
    print(f'  保存路径: {save_root.absolute()}')
    print('=' * 60 + '\n')

    try:
        while True:
            if dual_cap_mode:
                ret0, frame0 = cap0.read()
                ret1, frame1 = cap1.read()
                if not ret0 or not ret1:
                    print('警告: 读取帧失败，重试...')
                    time.sleep(0.01)
                    continue
            else:
                ret, big_frame = cap.read()
                if not ret:
                    print('警告: 读取帧失败，重试...')
                    time.sleep(0.01)
                    continue
                h, w = big_frame.shape[:2]
                mid = w // 2
                frame0 = big_frame[:, :mid, :]
                frame1 = big_frame[:, mid:, :]

            tick_counter += 1
            now = time.time()
            elapsed = now - last_tick
            if elapsed > 1.0:
                fps_display = tick_counter / elapsed
                tick_counter = 0
                last_tick = now

            # 显示
            preview_h = 480
            scale = preview_h / frame0.shape[0]
            preview_w = int(frame0.shape[1] * scale)
            f0_small = cv2.resize(frame0, (preview_w, preview_h))
            f1_small = cv2.resize(frame1, (preview_w, preview_h))

            # 左右拼接预览
            canvas = cv2.hconcat([f0_small, f1_small])
            # 添加标签
            cv2.putText(canvas, 'LEFT (Cam0)', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(canvas, 'RIGHT (Cam1)', (preview_w + 10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 状态栏
            status_color = (0, 0, 255) if recording else (200, 200, 200)
            status_text = f'[REC] Frame: {saved_count}' if recording else f'[STANDBY] Ready'
            cv2.putText(canvas, status_text, (10, preview_h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            cv2.putText(canvas, f'FPS: {fps_display:.1f}', (10, preview_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if recording:
                # 保存帧
                cam0_path = save_root / f'frame{frame_idx:04d}_cam0.jpg'
                cam1_path = save_root / f'frame{frame_idx:04d}_cam1.jpg'
                cv2.imwrite(str(cam0_path), frame0)
                cv2.imwrite(str(cam1_path), frame1)
                frame_idx += 1
                saved_count += 1

            cv2.imshow('Stereo Capture | r:Record q:Quit', canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:  # q or Esc
                break
            elif key == ord('r') or key == 32:  # r or Space
                recording = not recording
                if recording:
                    frame_idx = len(list(save_root.glob('frame*_cam0.jpg')))
                    print(f'[开始录制] 从第 {frame_idx} 帧继续...')
                else:
                    print(f'[停止录制] 共保存 {saved_count} 对帧')
                    saved_count = 0

    except KeyboardInterrupt:
        print('\n[中断] 用户退出')
    finally:
        if dual_cap_mode:
            cap0.release()
            cap1.release()
        else:
            cap0.release()
        cv2.destroyAllWindows()
        print(f'\n采集结束。图像保存在: {save_root.absolute()}')
        print(f'共 {len(list(save_root.glob("frame*_cam0.jpg")))} 对双目帧')


if __name__ == '__main__':
    main()

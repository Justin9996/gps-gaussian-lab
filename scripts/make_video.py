import argparse
import glob
import os

import cv2


def build_video(input_dir, output_path, fps):
    frame_paths = sorted(glob.glob(os.path.join(input_dir, '*.jpg')))
    if len(frame_paths) == 0:
        raise FileNotFoundError(f'No jpg frames found in: {input_dir}')

    first = cv2.imread(frame_paths[0])
    if first is None:
        raise RuntimeError(f'Cannot read first frame: {frame_paths[0]}')

    height, width = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame_path in frame_paths:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        if frame.shape[0] != height or frame.shape[1] != width:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        writer.write(frame)

    writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input-dir', required=True, help='Directory containing rendered jpg frames')
    parser.add_argument('-o', '--output', required=True, help='Output mp4 path')
    parser.add_argument('--fps', type=int, default=24, help='Output fps')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    build_video(args.input_dir, args.output, args.fps)
    print(f'Video saved to: {args.output}')

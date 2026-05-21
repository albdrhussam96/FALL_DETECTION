"""
dataset_preprocessing/generate_optical_flow.py
===============================================
Computes dense optical flow (Farneback) from raw video frames and saves
the x and y components as JPEG images compatible with the temporalnet scripts.

Usage:
    python dataset_preprocessing/generate_optical_flow.py \
        --input_dir /path/to/raw_frames \
        --output_dir /path/to/flow_images

Input structure expected:
    input_dir/
        Falls/
            fall0/ frame_00001.jpg ...
        NotFalls/
            notfall0/ frame_00001.jpg ...

Output structure:
    output_dir/
        Falls/
            fall0/ flow_x_00001.jpg flow_y_00001.jpg ...
        NotFalls/
            notfall0/ flow_x_00001.jpg flow_y_00001.jpg ...

Updated for Python 3.12 / OpenCV 4.x
"""

import os
import glob
import argparse
import numpy as np
import cv2


def compute_flow(frame1: np.ndarray, frame2: np.ndarray):
    """Return (flow_x, flow_y) as uint8 images scaled to [0, 255]."""
    g1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        g1, g2, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2,
        flags=0
    )

    # Normalise to [0, 255]
    def norm(arr):
        arr = arr - arr.min()
        mx = arr.max()
        if mx > 0:
            arr = arr / mx
        return (arr * 255).astype(np.uint8)

    return norm(flow[..., 0]), norm(flow[..., 1])


def process_video(src_dir: str, dst_dir: str) -> int:
    """Process one video folder. Returns number of flow frames written."""
    os.makedirs(dst_dir, exist_ok=True)

    frames = sorted(
        glob.glob(os.path.join(src_dir, '*.jpg')) +
        glob.glob(os.path.join(src_dir, '*.jpeg')) +
        glob.glob(os.path.join(src_dir, '*.png'))
    )

    if len(frames) < 2:
        print(f'  [SKIP] Not enough frames: {src_dir}')
        return 0

    count = 0
    for i in range(len(frames) - 1):
        f1 = cv2.imread(frames[i])
        f2 = cv2.imread(frames[i + 1])
        if f1 is None or f2 is None:
            continue

        fx, fy = compute_flow(f1, f2)
        idx = i + 1
        cv2.imwrite(os.path.join(dst_dir, f'flow_x_{idx:05d}.jpg'), fx)
        cv2.imwrite(os.path.join(dst_dir, f'flow_y_{idx:05d}.jpg'), fy)
        count += 1

    return count


def main(input_dir: str, output_dir: str) -> None:
    for category in ('Falls', 'NotFalls'):
        src_cat = os.path.join(input_dir,  category)
        dst_cat = os.path.join(output_dir, category)

        if not os.path.isdir(src_cat):
            print(f'[WARN] Category not found: {src_cat}')
            continue

        for video in sorted(os.listdir(src_cat)):
            src_video = os.path.join(src_cat, video)
            dst_video = os.path.join(dst_cat, video)
            if not os.path.isdir(src_video):
                continue

            n = process_video(src_video, dst_video)
            print(f'  {category}/{video}: {n} flow frames written.')

    print('Optical flow generation complete.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate optical flow images.')
    parser.add_argument('--input_dir',  required=True,
                        help='Root of raw frame dataset (Falls/ + NotFalls/)')
    parser.add_argument('--output_dir', required=True,
                        help='Destination for optical flow images')
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)

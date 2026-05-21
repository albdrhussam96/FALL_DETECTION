"""
brightness.py
=============
Script to generate darkened or dynamically lit images for fall detection experiments.
Corresponds to Section 4.5 of the paper:
    Núñez-Marcos et al. (2017) "Vision-Based Fall Detection with CNNs"

Updated for Python 3.12 / OpenCV 4.x
"""

import os
import glob
import numpy as np
import cv2

# ─────────────────────────────────────────────
# Configuration — edit these paths
# ─────────────────────────────────────────────
data_folder  = '/path/to/your/dataset'   # source dataset root (Falls/ & NotFalls/)
output_path  = '/path/to/output/dataset' # destination (will be created if absent)

# 'darken'  → experiment 4.5.1 (uniform darkening)
# anything else → experiment 4.5.2 (dynamic lighting change)
mode = 'darken'

darkness   = 50   # amount subtracted from each pixel  (0–255)
brightness = 80   # intensity of added dynamic light   (0–255)
# ─────────────────────────────────────────────


def darken_image(img: np.ndarray, amount: int) -> np.ndarray:
    """Subtract `amount` from every pixel, clipping at 0."""
    dark = np.zeros_like(img, dtype=np.uint8)
    dark.fill(amount)
    return cv2.subtract(img, dark)


def add_dynamic_light(img: np.ndarray, intensity: int) -> np.ndarray:
    """
    Add a circular gradient (simulated spotlight) to an image.
    The centre of the gradient is chosen randomly.
    """
    h, w = img.shape[:2]
    cx = np.random.randint(w // 4, 3 * w // 4)
    cy = np.random.randint(h // 4, 3 * h // 4)
    max_radius = int(np.sqrt(cx**2 + cy**2))

    # Build a radial gradient mask
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2).astype(np.float32)
    mask = np.clip(1.0 - dist / max_radius, 0.0, 1.0) * intensity
    mask = mask.astype(np.uint8)

    if len(img.shape) == 3:
        mask = np.stack([mask] * img.shape[2], axis=-1)

    return cv2.add(img, mask)


def process_dataset(data_folder: str, output_path: str, mode: str,
                    darkness: int, brightness: int) -> None:
    """Walk the dataset tree, transform every image, and mirror the structure."""
    supported = ('*.jpg', '*.jpeg', '*.png', '*.bmp')

    for category in ('Falls', 'NotFalls'):
        src_cat = os.path.join(data_folder, category)
        if not os.path.isdir(src_cat):
            print(f'[WARN] Category folder not found: {src_cat}')
            continue

        for video_dir in sorted(os.listdir(src_cat)):
            src_video = os.path.join(src_cat, video_dir)
            if not os.path.isdir(src_video):
                continue

            dst_video = os.path.join(output_path, category, video_dir)
            os.makedirs(dst_video, exist_ok=True)

            images = []
            for pattern in supported:
                images.extend(glob.glob(os.path.join(src_video, pattern)))
            images.sort()

            for img_path in images:
                img = cv2.imread(img_path)
                if img is None:
                    print(f'[WARN] Could not read: {img_path}')
                    continue

                if mode == 'darken':
                    result = darken_image(img, darkness)
                else:
                    result = add_dynamic_light(img, brightness)

                dst_path = os.path.join(dst_video, os.path.basename(img_path))
                cv2.imwrite(dst_path, result)

            print(f'[OK] {category}/{video_dir}: {len(images)} images processed.')


if __name__ == '__main__':
    os.makedirs(output_path, exist_ok=True)
    process_dataset(data_folder, output_path, mode, darkness, brightness)
    print('Done.')

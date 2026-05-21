"""
data_utils.py
=============
Shared utilities for loading and preprocessing optical-flow stacks
used by all temporalnet_*.py scripts.

Updated for Python 3.12 / TensorFlow 2.x
"""

import os
import glob
import numpy as np
import cv2
import h5py
from typing import Tuple, List, Optional


# ── Constants ──────────────────────────────────────────────────────────────
IMG_H = 224
IMG_W = 224
FLOW_FRAMES = 10          # number of consecutive OF frames per sample
CHANNELS    = 20          # 10 frames × 2 components (x, y)


# ── Image / stack helpers ───────────────────────────────────────────────────

def load_flow_stack(frame_paths_x: List[str],
                    frame_paths_y: List[str],
                    mean: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Build a (224, 224, 20) optical-flow stack from 10 x-component and
    10 y-component frame paths.

    Parameters
    ----------
    frame_paths_x : list of 10 file paths (flow_x_*.jpg)
    frame_paths_y : list of 10 file paths (flow_y_*.jpg)
    mean          : optional (224, 224, 20) array subtracted for normalisation

    Returns
    -------
    np.ndarray of shape (224, 224, 20), dtype float32
    """
    assert len(frame_paths_x) == FLOW_FRAMES
    assert len(frame_paths_y) == FLOW_FRAMES

    channels = []
    for px, py in zip(frame_paths_x, frame_paths_y):
        fx = cv2.imread(px, cv2.IMREAD_GRAYSCALE)
        fy = cv2.imread(py, cv2.IMREAD_GRAYSCALE)
        if fx is None or fy is None:
            raise FileNotFoundError(f'Cannot read {px} or {py}')
        fx = cv2.resize(fx, (IMG_W, IMG_H)).astype(np.float32)
        fy = cv2.resize(fy, (IMG_W, IMG_H)).astype(np.float32)
        channels.extend([fx, fy])

    stack = np.stack(channels, axis=-1)   # (224, 224, 20)

    if mean is not None:
        stack -= mean

    return stack


def load_mean_file(mean_path: str) -> np.ndarray:
    """Load a .npy or HDF5 mean file and return an array of shape (224,224,20)."""
    if mean_path.endswith('.npy'):
        return np.load(mean_path).astype(np.float32)
    with h5py.File(mean_path, 'r') as f:
        return np.array(f['mean']).astype(np.float32)


# ── Dataset loading ─────────────────────────────────────────────────────────

def collect_samples(data_folder: str) -> Tuple[List[Tuple], List[int]]:
    """
    Walk `data_folder/Falls` and `data_folder/NotFalls`, collect all valid
    optical-flow stacks (windows of 10 consecutive frames).

    Returns
    -------
    samples : list of (x_paths, y_paths)  — each element is one stack
    labels  : list of int  (1 = Fall, 0 = NotFall)
    """
    samples, labels = [], []

    for label, category in enumerate(['NotFalls', 'Falls']):
        cat_dir = os.path.join(data_folder, category)
        if not os.path.isdir(cat_dir):
            print(f'[WARN] Not found: {cat_dir}')
            continue

        for video in sorted(os.listdir(cat_dir)):
            video_dir = os.path.join(cat_dir, video)
            if not os.path.isdir(video_dir):
                continue

            xs = sorted(glob.glob(os.path.join(video_dir, 'flow_x_*.jpg')))
            ys = sorted(glob.glob(os.path.join(video_dir, 'flow_y_*.jpg')))

            if len(xs) < FLOW_FRAMES or len(ys) < FLOW_FRAMES:
                print(f'[WARN] Not enough frames in {video_dir}, skipping.')
                continue

            # Sliding window (step = 1)
            for i in range(len(xs) - FLOW_FRAMES + 1):
                samples.append((xs[i:i+FLOW_FRAMES], ys[i:i+FLOW_FRAMES]))
                labels.append(label)

    return samples, labels


def samples_to_arrays(samples: List[Tuple],
                      labels: List[int],
                      mean: Optional[np.ndarray] = None
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Convert sample list → (N, 224, 224, 20) float32 array + label array."""
    X = np.zeros((len(samples), IMG_H, IMG_W, CHANNELS), dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    for i, (xp, yp) in enumerate(samples):
        X[i] = load_flow_stack(xp, yp, mean)
        if (i + 1) % 100 == 0:
            print(f'  Loaded {i+1}/{len(samples)} stacks …')

    return X, y


# ── HDF5 feature I/O ────────────────────────────────────────────────────────

def save_features(features: np.ndarray, labels: np.ndarray,
                  features_path: str, labels_path: str) -> None:
    """Persist extracted VGG-16 features and labels to HDF5."""
    with h5py.File(features_path, 'w') as f:
        f.create_dataset('features', data=features)
    with h5py.File(labels_path, 'w') as f:
        f.create_dataset('labels', data=labels)
    print(f'Features saved → {features_path}')
    print(f'Labels   saved → {labels_path}')


def load_features(features_path: str,
                  labels_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load pre-extracted features and labels from HDF5."""
    with h5py.File(features_path, 'r') as f:
        features = np.array(f['features'])
    with h5py.File(labels_path, 'r') as f:
        labels = np.array(f['labels'])
    print(f'Loaded features: {features.shape}, labels: {labels.shape}')
    return features, labels


# ── Metrics helpers ─────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray,
                    y_pred: np.ndarray) -> dict:
    """
    Compute sensitivity, specificity, FAR, MDR, accuracy.
    Falls  = class 1
    NotFalls = class 0
    """
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    sensitivity = TP / (TP + FN + 1e-8)
    specificity = TN / (TN + FP + 1e-8)
    FAR         = FP / (TN + FP + 1e-8)   # False Alarm Rate
    MDR         = FN / (TP + FN + 1e-8)   # Missed Detection Rate
    accuracy    = (TP + TN) / (TP + TN + FP + FN + 1e-8)

    return dict(sensitivity=sensitivity, specificity=specificity,
                FAR=FAR, MDR=MDR, accuracy=accuracy)

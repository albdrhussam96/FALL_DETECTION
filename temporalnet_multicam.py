"""
temporalnet_multicam.py
=======================
Training & evaluation for the Multiple Cameras Fall Dataset (Multicam).
Uses leave-one-camera-out cross-validation.

Updated for Python 3.12 / TensorFlow 2.x
Note: mini_batch_size was 0 in original (bug); fixed to default 32.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras

from model import build_vgg16_flow, load_vgg16_weights, build_classifier
from data_utils import (load_mean_file, save_features as hdf5_save,
                        load_features as hdf5_load, compute_metrics,
                        IMG_H, IMG_W, CHANNELS, FLOW_FRAMES)
import glob
import h5py

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
data_folder     = '/path/to/Multicam/dataset'
mean_file       = '/path/to/flow_mean.npy'
vgg_16_weights  = '/path/to/vgg16_flow_weights.h5'

features_file   = 'features/multicam_features.h5'
labels_file     = 'features/multicam_labels.h5'
scene_cam_file  = 'features/multicam_scene_cam.npy'   # scene/camera index
weights_file    = 'weights/multicam_weights_cam{cam}.h5'

save_plots      = True
plots_folder    = 'plots'
save_features   = True
use_checkpoint  = False

batch_size      = 32          # was 0 in original (bug), fixed
epochs          = 50
learning_rate   = 1e-4
dropout_rate    = 0.5
class_weight_0  = 0.0005
# ─────────────────────────────────────────────────────────────


def collect_multicam_samples(data_folder):
    """
    Walk Multicam structure: scene_X/camera_Y/{Falls,NotFalls}/video_Z/
    Returns (all_X, all_y, scene_cam_ids) where scene_cam_ids identifies
    which (scene, camera) each sample belongs to (used for LOCO-CV).
    """
    import cv2

    all_features = []
    all_labels   = []
    all_scene_cam = []

    mean = load_mean_file(mean_file) if os.path.exists(mean_file) else None

    backbone = build_vgg16_flow(input_shape=(IMG_H, IMG_W, CHANNELS))
    if os.path.exists(vgg_16_weights):
        load_vgg16_weights(backbone, vgg_16_weights)
    backbone.trainable = False

    scene_dirs = sorted(glob.glob(os.path.join(data_folder, 'scene_*')))
    for scene_dir in scene_dirs:
        scene_id = os.path.basename(scene_dir)
        cam_dirs = sorted(glob.glob(os.path.join(scene_dir, 'camera_*')))

        for cam_dir in cam_dirs:
            cam_id = os.path.basename(cam_dir)
            print(f'  Processing {scene_id}/{cam_id} …')

            stacks, labels = [], []
            for label, category in enumerate(['NotFalls', 'Falls']):
                cat_dir = os.path.join(cam_dir, category)
                if not os.path.isdir(cat_dir):
                    continue
                for video in sorted(os.listdir(cat_dir)):
                    video_dir = os.path.join(cat_dir, video)
                    xs = sorted(glob.glob(os.path.join(video_dir, 'flow_x_*.jpg')))
                    ys = sorted(glob.glob(os.path.join(video_dir, 'flow_y_*.jpg')))
                    if len(xs) < FLOW_FRAMES:
                        continue
                    for i in range(len(xs) - FLOW_FRAMES + 1):
                        channels = []
                        for px, py in zip(xs[i:i+FLOW_FRAMES], ys[i:i+FLOW_FRAMES]):
                            fx = cv2.imread(px, cv2.IMREAD_GRAYSCALE)
                            fy = cv2.imread(py, cv2.IMREAD_GRAYSCALE)
                            fx = cv2.resize(fx, (IMG_W, IMG_H)).astype(np.float32)
                            fy = cv2.resize(fy, (IMG_W, IMG_H)).astype(np.float32)
                            channels.extend([fx, fy])
                        stack = np.stack(channels, axis=-1)
                        if mean is not None:
                            stack -= mean
                        stacks.append(stack)
                        labels.append(label)

            if not stacks:
                continue

            X_cam = np.array(stacks, dtype=np.float32)
            feats = backbone.predict(X_cam, batch_size=16, verbose=0)
            sc_id = f'{scene_id}/{cam_id}'

            all_features.extend(feats)
            all_labels.extend(labels)
            all_scene_cam.extend([sc_id] * len(labels))

    return (np.array(all_features),
            np.array(all_labels),
            np.array(all_scene_cam))


def main():
    if save_features:
        features, labels, scene_cam = collect_multicam_samples(data_folder)
        hdf5_save(features, labels, features_file, labels_file)
        np.save(scene_cam_file, scene_cam)
    else:
        features, labels = hdf5_load(features_file, labels_file)
        scene_cam = np.load(scene_cam_file, allow_pickle=True)

    unique_cams = np.unique(scene_cam)
    all_metrics = []

    for cam_idx, cam_id in enumerate(unique_cams):
        print(f'\n=== Leave-out camera: {cam_id} ({cam_idx+1}/{len(unique_cams)}) ===')
        val_mask   = scene_cam == cam_id
        train_mask = ~val_mask

        X_tr,  y_tr  = features[train_mask], labels[train_mask]
        X_val, y_val = features[val_mask],   labels[val_mask]

        ckpt_path = weights_file.format(cam=cam_idx)
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

        if use_checkpoint:
            clf = build_classifier(feature_size=features.shape[1])
            clf.load_weights(ckpt_path)
        else:
            clf = build_classifier(feature_size=features.shape[1],
                                   dropout_rate=dropout_rate)
            clf.compile(
                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            history = clf.fit(
                X_tr, y_tr,
                validation_data=(X_val, y_val),
                epochs=epochs, batch_size=batch_size,
                class_weight={0: class_weight_0, 1: 1.0 - class_weight_0},
                callbacks=[
                    keras.callbacks.ModelCheckpoint(ckpt_path, save_best_only=True,
                                                    monitor='val_accuracy'),
                    keras.callbacks.EarlyStopping(patience=10,
                                                  restore_best_weights=True)
                ],
                verbose=1
            )
            if save_plots:
                os.makedirs(plots_folder, exist_ok=True)
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                axes[0].plot(history.history['accuracy'],     label='train')
                axes[0].plot(history.history['val_accuracy'], label='val')
                axes[0].set_title(f'Multicam cam{cam_idx} — Accuracy'); axes[0].legend()
                axes[1].plot(history.history['loss'],     label='train')
                axes[1].plot(history.history['val_loss'], label='val')
                axes[1].set_title(f'Multicam cam{cam_idx} — Loss'); axes[1].legend()
                fig.savefig(os.path.join(plots_folder, f'multicam_cam{cam_idx}.png'))
                plt.close(fig)

        y_pred  = np.argmax(clf.predict(X_val), axis=1)
        metrics = compute_metrics(y_val, y_pred)
        all_metrics.append(metrics)
        for k, v in metrics.items():
            print(f'  {k}: {v*100:.2f}%')

    print('\n=== Multicam — Average results ===')
    for k in all_metrics[0]:
        vals = [m[k] for m in all_metrics]
        print(f'  {k:15s}: {np.mean(vals)*100:.2f}% ± {np.std(vals)*100:.2f}%')


if __name__ == '__main__':
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    main()

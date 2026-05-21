"""
temporalnet_combined.py
=======================
Multi-dataset (combined) training experiment — Section 4.6 of the paper.
Loads pre-extracted features from URFD, FDD, and Multicam, then trains
a single classifier head with leave-one-dataset-out cross-validation.

Updated for Python 3.12 / TensorFlow 2.x
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras

from model import build_classifier
from data_utils import load_features as hdf5_load, compute_metrics

# ─────────────────────────────────────────────────────────────
# Configuration — point to the pre-extracted HDF5 feature files
# ─────────────────────────────────────────────────────────────
datasets = {
    'URFD':    ('features/urfd_features.h5',     'features/urfd_labels.h5'),
    'FDD':     ('features/fdd_features.h5',      'features/fdd_labels.h5'),
    'Multicam':('features/multicam_features.h5', 'features/multicam_labels.h5'),
}

weights_file    = 'weights/combined_weights_leave_{name}.h5'
save_plots      = True
plots_folder    = 'plots'
use_checkpoint  = False

batch_size      = 32
epochs          = 50
learning_rate   = 1e-4
dropout_rate    = 0.5
class_weight_0  = 0.0005
# ─────────────────────────────────────────────────────────────


def load_all_datasets():
    all_features, all_labels, all_sources = [], [], []
    for name, (feat_path, lbl_path) in datasets.items():
        if not os.path.exists(feat_path):
            print(f'[WARN] Feature file not found: {feat_path} — skipping {name}')
            continue
        feat, lbl = hdf5_load(feat_path, lbl_path)
        all_features.append(feat)
        all_labels.append(lbl)
        all_sources.extend([name] * len(lbl))
        print(f'  {name}: {len(lbl)} samples loaded.')

    return (np.vstack(all_features),
            np.concatenate(all_labels),
            np.array(all_sources))


def main():
    print('=== Loading all dataset features …')
    features, labels, sources = load_all_datasets()

    unique_datasets = list(datasets.keys())
    all_metrics = []

    for left_out in unique_datasets:
        print(f'\n=== Leave-out dataset: {left_out} ===')
        val_mask   = sources == left_out
        train_mask = ~val_mask

        if val_mask.sum() == 0:
            print(f'  [SKIP] No samples for {left_out}')
            continue

        X_tr,  y_tr  = features[train_mask], labels[train_mask]
        X_val, y_val = features[val_mask],   labels[val_mask]

        ckpt_path = weights_file.format(name=left_out)
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

        if use_checkpoint:
            clf = build_classifier(feature_size=features.shape[1])
            clf.load_weights(ckpt_path)
        else:
            clf = build_classifier(feature_size=features.shape[1],
                                   num_classes=2,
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
                axes[0].set_title(f'Combined (leave-out {left_out}) — Accuracy')
                axes[0].legend()
                axes[1].plot(history.history['loss'],     label='train')
                axes[1].plot(history.history['val_loss'], label='val')
                axes[1].set_title(f'Combined (leave-out {left_out}) — Loss')
                axes[1].legend()
                fig.savefig(os.path.join(plots_folder,
                                         f'combined_leave_{left_out}.png'))
                plt.close(fig)

        y_pred  = np.argmax(clf.predict(X_val), axis=1)
        metrics = compute_metrics(y_val, y_pred)
        all_metrics.append(metrics)
        for k, v in metrics.items():
            print(f'  {k}: {v*100:.2f}%')

    if all_metrics:
        print('\n=== Combined — Average results ===')
        for k in all_metrics[0]:
            vals = [m[k] for m in all_metrics]
            print(f'  {k:15s}: {np.mean(vals)*100:.2f}% ± {np.std(vals)*100:.2f}%')


if __name__ == '__main__':
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    main()

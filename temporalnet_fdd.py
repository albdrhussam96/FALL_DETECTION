"""
temporalnet_fdd.py
==================
Training & evaluation script for the Fall Detection Dataset (FDD).
Uses 5-fold cross-validation (same protocol as URFD).

Updated for Python 3.12 / TensorFlow 2.x
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import StratifiedKFold

from model import build_vgg16_flow, load_vgg16_weights, build_classifier
from data_utils import (collect_samples, samples_to_arrays, load_mean_file,
                        save_features as hdf5_save, load_features as hdf5_load,
                        compute_metrics)

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
data_folder     = '/path/to/FDD/dataset'
mean_file       = '/path/to/flow_mean.npy'
vgg_16_weights  = '/path/to/vgg16_flow_weights.h5'

features_file   = 'features/fdd_features.h5'
labels_file     = 'features/fdd_labels.h5'
weights_file    = 'weights/fdd_weights_{fold}.h5'

save_plots      = True
plots_folder    = 'plots'
save_features   = True
use_checkpoint  = False

num_folds       = 5
batch_size      = 32
epochs          = 50
learning_rate   = 1e-4
dropout_rate    = 0.5
class_weight_0  = 0.0005
# ─────────────────────────────────────────────────────────────


def extract_features(data_folder, mean_file, vgg_16_weights):
    samples, labels = collect_samples(data_folder)
    mean = load_mean_file(mean_file) if os.path.exists(mean_file) else None
    X, y = samples_to_arrays(samples, labels, mean)

    backbone = build_vgg16_flow(input_shape=(224, 224, 20))
    if os.path.exists(vgg_16_weights):
        load_vgg16_weights(backbone, vgg_16_weights)
    backbone.trainable = False

    features = backbone.predict(X, batch_size=16, verbose=1)
    return features, y


def run_fold(features, labels, fold_idx, train_idx, val_idx):
    X_tr,  y_tr  = features[train_idx], labels[train_idx]
    X_val, y_val = features[val_idx],   labels[val_idx]

    clf = build_classifier(feature_size=features.shape[1],
                           num_classes=2,
                           dropout_rate=dropout_rate)
    clf.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    ckpt_path = weights_file.format(fold=fold_idx)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt_path, save_best_only=True,
                                        monitor='val_accuracy'),
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    ]

    history = clf.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        class_weight={0: class_weight_0, 1: 1.0 - class_weight_0},
        callbacks=callbacks, verbose=1
    )

    y_pred = np.argmax(clf.predict(X_val), axis=1)
    metrics = compute_metrics(y_val, y_pred)

    if save_plots:
        os.makedirs(plots_folder, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history['accuracy'],     label='train')
        axes[0].plot(history.history['val_accuracy'], label='val')
        axes[0].set_title(f'FDD Fold {fold_idx} — Accuracy'); axes[0].legend()
        axes[1].plot(history.history['loss'],     label='train')
        axes[1].plot(history.history['val_loss'], label='val')
        axes[1].set_title(f'FDD Fold {fold_idx} — Loss'); axes[1].legend()
        fig.savefig(os.path.join(plots_folder, f'fdd_fold{fold_idx}.png'))
        plt.close(fig)

    return metrics


def main():
    if save_features:
        features, labels = extract_features(data_folder, mean_file, vgg_16_weights)
        hdf5_save(features, labels, features_file, labels_file)
    else:
        features, labels = hdf5_load(features_file, labels_file)

    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    all_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(features, labels), start=1):
        print(f'\n=== FDD Fold {fold_idx}/{num_folds} ===')

        if use_checkpoint:
            clf = build_classifier(feature_size=features.shape[1])
            clf.load_weights(weights_file.format(fold=fold_idx))
            y_pred = np.argmax(clf.predict(features[val_idx]), axis=1)
            metrics = compute_metrics(labels[val_idx], y_pred)
        else:
            metrics = run_fold(features, labels, fold_idx, train_idx, val_idx)

        all_metrics.append(metrics)
        for k, v in metrics.items():
            print(f'  {k}: {v*100:.2f}%')

    print('\n=== FDD — Average results ===')
    for k in all_metrics[0]:
        vals = [m[k] for m in all_metrics]
        print(f'  {k:15s}: {np.mean(vals)*100:.2f}% ± {np.std(vals)*100:.2f}%')


if __name__ == '__main__':
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    main()

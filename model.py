"""
model.py
========
Builds the temporal (optical-flow) VGG-16 network used for fall detection.

Architecture
------------
Input  : 224 × 224 × 20  (10 optical-flow frames × 2 components, x & y)
Backbone: VGG-16 up to fc6  (weights pre-trained on UCF-101 optical flow)
Head    : fc7 (4096) → Dropout → fc8 (2 classes, softmax)

Updated for TensorFlow 2.x / Keras (tf.keras)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import h5py


def build_vgg16_flow(input_shape=(224, 224, 20)) -> keras.Sequential:
    """
    Return the VGG-16 feature extractor (up to and including fc6).
    The final classification head is NOT included here — it is added
    per-experiment in each temporalnet_*.py script.
    """
    model = keras.Sequential(name='vgg16_flow_fc6')

    # Block 1
    model.add(layers.Conv2D(64, (3,3), activation='relu', padding='same',
                            input_shape=input_shape, name='conv1_1'))
    model.add(layers.Conv2D(64, (3,3), activation='relu', padding='same', name='conv1_2'))
    model.add(layers.MaxPooling2D((2,2), strides=(2,2), name='pool1'))

    # Block 2
    model.add(layers.Conv2D(128, (3,3), activation='relu', padding='same', name='conv2_1'))
    model.add(layers.Conv2D(128, (3,3), activation='relu', padding='same', name='conv2_2'))
    model.add(layers.MaxPooling2D((2,2), strides=(2,2), name='pool2'))

    # Block 3
    model.add(layers.Conv2D(256, (3,3), activation='relu', padding='same', name='conv3_1'))
    model.add(layers.Conv2D(256, (3,3), activation='relu', padding='same', name='conv3_2'))
    model.add(layers.Conv2D(256, (3,3), activation='relu', padding='same', name='conv3_3'))
    model.add(layers.MaxPooling2D((2,2), strides=(2,2), name='pool3'))

    # Block 4
    model.add(layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv4_1'))
    model.add(layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv4_2'))
    model.add(layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv4_3'))
    model.add(layers.MaxPooling2D((2,2), strides=(2,2), name='pool4'))

    # Block 5
    model.add(layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv5_1'))
    model.add(layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv5_2'))
    model.add(layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv5_3'))
    model.add(layers.MaxPooling2D((2,2), strides=(2,2), name='pool5'))

    # Fully-connected layers
    model.add(layers.Flatten(name='flatten'))
    model.add(layers.Dense(4096, activation='relu', name='fc6'))

    return model


def load_vgg16_weights(model: keras.Sequential, weights_path: str) -> None:
    """
    Load pre-trained VGG-16 weights from an HDF5 file (Keras 1 format).
    Only layers whose names match between the file and the model are loaded.
    """
    print(f'Loading VGG-16 weights from: {weights_path}')
    with h5py.File(weights_path, 'r') as f:
        layer_names = list(f.attrs.get('layer_names', []))
        for layer in model.layers:
            if layer.name in layer_names:
                g = f[layer.name]
                weight_names = list(g.attrs.get('weight_names', []))
                weight_values = [g[wn] for wn in weight_names]
                layer.set_weights(weight_values)
                print(f'  Loaded weights for layer: {layer.name}')


def build_classifier(feature_size: int = 4096,
                     num_classes: int = 2,
                     dropout_rate: float = 0.5) -> keras.Sequential:
    """
    Lightweight classification head trained on top of frozen VGG-16 features.
    Input: feature vector of size `feature_size` (output of fc6).
    """
    head = keras.Sequential(name='classifier_head')
    head.add(layers.Input(shape=(feature_size,)))
    head.add(layers.Dense(4096, activation='relu', name='fc7'))
    head.add(layers.Dropout(dropout_rate, name='drop7'))
    head.add(layers.Dense(num_classes, activation='softmax', name='predictions'))
    return head

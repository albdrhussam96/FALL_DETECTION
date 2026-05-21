# Fall Detection with CNNs and Optical Flow

Python 3.12 / TensorFlow 2.x port of:

> Núñez-Marcos, A., Azkune, G., & Arganda-Carreras, I. (2017).  
> *Vision-Based Fall Detection with Convolutional Neural Networks*  
> Wireless Communications and Mobile Computing, 2017.

---

## Project Structure

```
fall_detection/
├── model.py                          # VGG-16 backbone + classifier head
├── data_utils.py                     # Data loading, preprocessing, metrics
├── brightness.py                     # Image brightness augmentation (Sec 4.5)
├── temporalnet_urfd.py               # URFD dataset — 5-fold CV
├── temporalnet_fdd.py                # FDD dataset  — 5-fold CV
├── temporalnet_multicam.py           # Multicam     — leave-one-camera-out CV
├── temporalnet_combined.py           # All datasets — leave-one-dataset-out
├── requirements.txt
└── dataset_preprocessing/
    └── generate_optical_flow.py      # Compute Farnebäck optical flow from frames
```

---

## Requirements

```bash
pip install -r requirements.txt
```

Tested with **Python 3.12**, TensorFlow ≥ 2.13, OpenCV 4.x.

---

## Quick Start

### 1. Download required files

| File | Description |
|------|-------------|
| [VGG-16 weights](https://drive.google.com/file/d/0B4i3D0pfGJjYNWxYTVUtNGtRcUE/view) | Pre-trained on UCF-101 optical flow |
| [Mean file](https://drive.google.com/file/d/1pPIArqld82TgTJuBHEibppkc-YLvQmVk/view) | Normalisation mean for optical flow |

### 2. Prepare your dataset

Expected structure:

```
dataset/
    Falls/
        fall0/
            flow_x_00001.jpg
            flow_y_00001.jpg
            ...
    NotFalls/
        notfall0/
            flow_x_00001.jpg
            ...
```

If you have raw video frames, generate optical flow first:

```bash
python dataset_preprocessing/generate_optical_flow.py \
    --input_dir /path/to/raw_frames \
    --output_dir /path/to/flow_dataset
```

### 3. Edit paths in the script

Open `temporalnet_urfd.py` (or the relevant script) and set:

```python
data_folder    = '/path/to/your/dataset'
mean_file      = '/path/to/flow_mean.npy'
vgg_16_weights = '/path/to/vgg16_flow_weights.h5'
```

### 4. Run training

```bash
# First run: extract and cache VGG-16 features (save_features = True)
python temporalnet_urfd.py

# Subsequent runs: load cached features (set save_features = False in script)
python temporalnet_urfd.py

# Evaluation only with saved checkpoints (set use_checkpoint = True)
python temporalnet_urfd.py
```

---

## Key variables (per script)

| Variable | Description |
|----------|-------------|
| `save_features` | `True` → extract & save fc6 features; `False` → load from HDF5 |
| `use_checkpoint` | `True` → skip training, evaluate saved weights |
| `data_folder` | Path to dataset root |
| `mean_file` | Path to normalisation mean (`.npy` or HDF5) |
| `vgg_16_weights` | Path to pre-trained VGG-16 weights (HDF5) |
| `class_weight_0` | Loss weight for the NotFall class (handles imbalance) |

---

## Brightness experiments (Section 4.5)

```bash
# Edit data_folder, output_path, mode in brightness.py, then:
python brightness.py
```

Set `mode = 'darken'` for experiment 4.5.1 or any other value for 4.5.2.

---

## الكشف المباشر عبر كاميرا اللابتوب

### التشغيل السريع (بدون ملفات أوزان)
```bash
python live_detection.py
```
يعمل بوضع **lite** تلقائياً باستخدام MobileNetV2 المدرَّب على ImageNet — لا يتطلب أي ملفات خارجية.

### التشغيل بالنموذج الكامل (دقة الورقة البحثية)
```bash
python live_detection.py \
    --mode full \
    --vgg    /path/to/vgg16_flow_weights.h5 \
    --weights weights/urfd_weights_1.h5 \
    --mean   flow_mean.npy \
    --threshold 0.7
```

### خيارات سطر الأوامر

| الخيار | الافتراضي | الوصف |
|--------|-----------|-------|
| `--cam` | `0` | رقم الكاميرا (جرّب `1` إن لم تعمل `0`) |
| `--mode` | `lite` | `full` = VGG-16 كامل \| `lite` = MobileNetV2 سريع |
| `--weights` | — | أوزان رأس التصنيف `.h5` (للوضع full) |
| `--vgg` | — | أوزان VGG-16 `.h5` (للوضع full) |
| `--mean` | — | ملف المتوسط `.npy` |
| `--threshold` | `0.7` | عتبة احتمال السقوط للتنبيه (0–1) |
| `--no-flow` | — | إخفاء معاينة تدفق الحركة |
| `--save-dir` | `screenshots` | مجلد حفظ اللقطات |

### اختصارات لوحة المفاتيح

| المفتاح | الوظيفة |
|---------|---------|
| `Q` / `ESC` | إنهاء البرنامج |
| `S` | حفظ لقطة الشاشة |
| `R` | إعادة تعيين المخزن المؤقت |

### ما يظهر على الشاشة
- **شريط علوي**: الحالة (`✓ Normal` أو `⚠ FALL DETECTED`) + شريط احتمال السقوط
- **إطار أحمر وامض**: يظهر عند اكتشاف سقوط ويبقى 30 إطاراً
- **معاينة تدفق الحركة**: زاوية يسرى سفلية (مكوّنا x و y بالألوان)
- **شريط سفلي**: FPS، الوضع، حالة المخزن المؤقت

### الفرق بين الوضعين

| | `lite` | `full` |
|-|--------|--------|
| يتطلب ملفات خارجية | ❌ | ✅ |
| السرعة | سريع (~30fps) | أبطأ (~5-15fps) |
| الدقة | تقريبية | دقة الورقة البحثية |
| المدخل | إطار RGB واحد | مكدس 10 إطارات OF |

---

## Changes from original (Python 2.7 / Keras 1)

| Original | This port |
|----------|-----------|
| Python 2.7 | Python 3.12 |
| Keras 1.2 standalone | `tf.keras` (TensorFlow 2.x) |
| TensorFlow 1.12 | TensorFlow ≥ 2.13 |
| OpenCV 3.1 | OpenCV 4.x |
| Hardcoded Unix paths | Configurable variables per script |
| `brightness.py` bug (`brightness` used before assignment) | Fixed |
| `mini_batch_size = 0` in multicam (bug) | Fixed to 32 |
| `matplotlib` with interactive backend | `Agg` backend (works without display) |
| `tensorflow` + `tensorflow-gpu` in requirements | Single `tensorflow` package |

---

## Expected results (URFD, 5-fold CV)

| Sensitivity | Specificity | FAR | MDR | Accuracy |
|-------------|-------------|-----|-----|----------|
| 99.67% ±0.67% | 98.57% ±0.56% | 1.43% ±0.56% | 0.33% ±0.67% | 98.63% ±0.52% |

Results may vary slightly depending on random seed and TF version.

"""
live_detection.py
=================
كشف السقوط في الوقت الفعلي عبر كاميرا اللابتوب.

الأوضاع
-------
  vision   (افتراضي) — خوارزميات رؤية حاسوبية كلاسيكية، لا تحتاج أي ملفات خارجية.
               تعتمد على: تدفق الحركة + الصندوق المحيط + نسبة الأبعاد + سرعة المركز.
  full     — VGG-16 + رأس تصنيف مدرّب (يتطلب --vgg و --weights).

الاستخدام
---------
  # تشغيل فوري بدون ملفات
  python live_detection.py

  # وضع full بالأوزان المدرّبة
  python live_detection.py --mode full \\
      --vgg vgg16_flow_weights.h5 \\
      --weights weights/urfd_weights_1.h5 \\
      --mean flow_mean.npy

اختصارات لوحة المفاتيح
-----------------------
  Q / ESC  → إنهاء
  S        → حفظ لقطة الشاشة
  R        → إعادة تعيين
  +/-      → رفع/خفض عتبة الكشف
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time
from datetime import datetime
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

# ── TensorFlow اختياري ────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_OK = True
except ImportError:
    TF_OK = False

# ══════════════════════════════════════════════════════════════════════════════
# ثوابت عامة
# ══════════════════════════════════════════════════════════════════════════════
IMG_H       = 224
IMG_W       = 224
FLOW_FRAMES = 10          # إطارات تدفق الحركة في كل نافذة تنبؤ (VGG-16)

# ألوان BGR
C_GREEN  = (30,  200,  30)
C_RED    = (20,   20, 220)
C_ORANGE = (20,  140, 255)
C_WHITE  = (240, 240, 240)
C_DARK   = (25,   25,  25)
C_GRAY   = (120, 120, 120)
FONT     = cv2.FONT_HERSHEY_SIMPLEX

# ══════════════════════════════════════════════════════════════════════════════
# ① محرك الكشف بالرؤية الحاسوبية (vision mode) — يعمل 100% بدون ملفات
# ══════════════════════════════════════════════════════════════════════════════

class VisionFallEngine:
    """
    يكشف السقوط اعتماداً على أربع ميزات مشتقة من تدفق الحركة والصندوق المحيط:

    1. نسبة الأبعاد (Aspect Ratio) — الجسم يصبح أفقياً عند السقوط
    2. سرعة المركز الرأسية (Vertical velocity) — سقوط حاد للمركز
    3. كثافة حركة الجسم (Motion magnitude) — حركة مفاجئة وقوية
    4. تغيّر نسبة الأبعاد بمرور الوقت (AR derivative)

    يُمرَّر الناتج عبر آلية حالة بسيطة (state machine) لتجنّب الإنذارات الكاذبة.
    """

    def __init__(self, threshold: float = 0.55,
                 history: int = 8, alert_hold: int = 45):
        self.thr        = threshold
        self.hold       = alert_hold
        self._alert_ctr = 0

        # سجل ميزات الإطارات الأخيرة
        self._ar_hist:  Deque[float] = collections.deque(maxlen=history)
        self._cy_hist:  Deque[float] = collections.deque(maxlen=history)
        self._mag_hist: Deque[float] = collections.deque(maxlen=history)
        self._prob_hist: Deque[float] = collections.deque(maxlen=5)

        # خلفية ديناميكية لفصل المقدّمة
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=50, detectShadows=False)

    # ── معالجة إطار واحد ────────────────────────────────────────────────────
    def process(self, frame: np.ndarray,
                flow_xy: Optional[Tuple[np.ndarray, np.ndarray]]
                ) -> Tuple[float, dict]:
        """
        يُغذَّى بالإطار الحالي وزوج (fx, fy) من تدفق الحركة.
        يُعيد (fall_probability ∈ [0,1], info_dict).
        """
        h, w = frame.shape[:2]

        # ── أ) فصل المقدّمة ─────────────────────────────────────────────────
        fg_mask = self._bg.apply(frame)
        fg_mask = cv2.morphologyEx(
            fg_mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        fg_mask = cv2.morphologyEx(
            fg_mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        # ── ب) صندوق محيط للجسم ─────────────────────────────────────────────
        cnts, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bbox  = None
        ar    = 1.0   # نسبة العرض/الارتفاع
        cx, cy = w / 2, h / 2

        if cnts:
            # أكبر كتلة حركة
            biggest = max(cnts, key=cv2.contourArea)
            area    = cv2.contourArea(biggest)
            if area > 1500:               # تجاهل الضوضاء الصغيرة
                x, y, bw, bh = cv2.boundingRect(biggest)
                bbox = (x, y, bw, bh)
                ar   = bw / (bh + 1e-6)
                cx   = x + bw / 2
                cy   = y + bh / 2

        # ── ج) كثافة تدفق الحركة ────────────────────────────────────────────
        mag = 0.0
        if flow_xy is not None:
            fx, fy = flow_xy
            mag = float(np.mean(np.sqrt(fx.astype(float)**2 +
                                        fy.astype(float)**2))) / 128.0

        self._ar_hist.append(ar)
        self._cy_hist.append(cy / h)       # مُطبَّع [0,1]
        self._mag_hist.append(mag)

        # ── د) احتساب الميزات ───────────────────────────────────────────────
        mean_ar   = float(np.mean(self._ar_hist))
        mean_mag  = float(np.mean(self._mag_hist))

        # تغيّر نسبة الأبعاد
        dar = 0.0
        if len(self._ar_hist) >= 4:
            dar = float(np.mean(list(self._ar_hist)[-2:])) - \
                  float(np.mean(list(self._ar_hist)[:2]))

        # سرعة مركز الجسم الرأسية (موجبة = سقوط للأسفل)
        v_cy = 0.0
        if len(self._cy_hist) >= 4:
            v_cy = float(np.mean(list(self._cy_hist)[-2:])) - \
                   float(np.mean(list(self._cy_hist)[:2]))

        # ── هـ) تجميع الاحتمال (قاعدة تجريبية مُعايَرة) ─────────────────────
        score = 0.0

        # نسبة أبعاد > 1.4 ← الجسم أفقي
        score += min(max((mean_ar - 1.4) / 1.5, 0.0), 1.0) * 0.35

        # تغيّر نسبة الأبعاد موجب وكبير
        score += min(max(dar / 1.2, 0.0), 1.0) * 0.25

        # مركز الجسم ينزل بسرعة
        score += min(max(v_cy / 0.15, 0.0), 1.0) * 0.20

        # حركة قوية مفاجئة
        score += min(max((mean_mag - 0.15) / 0.5, 0.0), 1.0) * 0.20

        self._prob_hist.append(score)
        prob = float(np.mean(self._prob_hist))   # تمهيد

        # ── و) آلة الحالة للتنبيه ──────────────────────────────────────────
        if prob >= self.thr:
            self._alert_ctr = self.hold
        alert = self._alert_ctr > 0
        self._alert_ctr = max(0, self._alert_ctr - 1)

        info = dict(prob=prob, ar=ar, v_cy=v_cy, mag=mean_mag,
                    dar=dar, bbox=bbox, fg_mask=fg_mask, alert=alert)
        return prob, info

    def reset(self):
        self._ar_hist.clear()
        self._cy_hist.clear()
        self._mag_hist.clear()
        self._prob_hist.clear()
        self._alert_ctr = 0

# ══════════════════════════════════════════════════════════════════════════════
# ② محرك VGG-16 (full mode)
# ══════════════════════════════════════════════════════════════════════════════

def _build_vgg16_backbone():
    from tensorflow.keras import layers, Input, Model
    inp = Input(shape=(IMG_H, IMG_W, 20), name='flow_input')
    x = layers.Conv2D(64,  (3,3), activation='relu', padding='same', name='conv1_1')(inp)
    x = layers.Conv2D(64,  (3,3), activation='relu', padding='same', name='conv1_2')(x)
    x = layers.MaxPooling2D((2,2), strides=(2,2))(x)
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same', name='conv2_1')(x)
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same', name='conv2_2')(x)
    x = layers.MaxPooling2D((2,2), strides=(2,2))(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same', name='conv3_1')(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same', name='conv3_2')(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same', name='conv3_3')(x)
    x = layers.MaxPooling2D((2,2), strides=(2,2))(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv4_1')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv4_2')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv4_3')(x)
    x = layers.MaxPooling2D((2,2), strides=(2,2))(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv5_1')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv5_2')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same', name='conv5_3')(x)
    x = layers.MaxPooling2D((2,2), strides=(2,2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(4096, activation='relu', name='fc6')(x)
    return Model(inp, x, name='vgg16_backbone')


def _build_clf_head():
    from tensorflow.keras import layers, Input, Model
    inp = Input(shape=(4096,))
    x   = layers.Dense(4096, activation='relu', name='fc7')(inp)
    x   = layers.Dropout(0.5)(x)
    out = layers.Dense(2, activation='softmax', name='predictions')(x)
    return Model(inp, out)


class VGGFallEngine:
    """محرك VGG-16 للوضع full — يتطلب ملفات الأوزان."""

    def __init__(self, vgg_path: str, weights_path: str,
                 mean_path: Optional[str], threshold: float,
                 alert_hold: int = 45):
        import h5py

        self.thr        = threshold
        self.hold       = alert_hold
        self._alert_ctr = 0
        self._prob_hist: Deque[float] = collections.deque(maxlen=5)
        self.mean       = None

        print('[INFO] بناء VGG-16 …')
        self.backbone = _build_vgg16_backbone()
        self.head     = _build_clf_head()

        # تحميل أوزان VGG-16
        if vgg_path and os.path.exists(vgg_path):
            print(f'[INFO] تحميل أوزان VGG-16: {vgg_path}')
            with h5py.File(vgg_path, 'r') as f:
                lnames = list(f.attrs.get('layer_names', []))
                for layer in self.backbone.layers:
                    if layer.name in lnames:
                        g  = f[layer.name]
                        wn = list(g.attrs.get('weight_names', []))
                        layer.set_weights([g[n] for n in wn])
                        print(f'   ✓ {layer.name}')
        else:
            print('[WARN] ملف أوزان VGG-16 غير موجود.')

        # تحميل أوزان المصنّف
        if weights_path and os.path.exists(weights_path):
            print(f'[INFO] تحميل أوزان المصنّف: {weights_path}')
            self.head.load_weights(weights_path)
        else:
            print('[WARN] ملف أوزان المصنّف غير موجود.')

        # ملف المتوسط
        if mean_path and os.path.exists(mean_path):
            self.mean = np.load(mean_path).astype(np.float32)
            print(f'[INFO] ملف المتوسط محمّل.')

        self.flow_buf: Deque = collections.deque(maxlen=FLOW_FRAMES)

    def push_flow(self, fx: np.ndarray, fy: np.ndarray):
        self.flow_buf.append((fx, fy))

    def predict(self) -> Tuple[float, bool]:
        if len(self.flow_buf) < FLOW_FRAMES:
            return 0.0, False

        channels = []
        for fx, fy in self.flow_buf:
            channels.append(cv2.resize(fx, (IMG_W, IMG_H)).astype(np.float32))
            channels.append(cv2.resize(fy, (IMG_W, IMG_H)).astype(np.float32))
        stack = np.stack(channels, axis=-1)[np.newaxis]
        if self.mean is not None:
            stack -= self.mean

        feats = self.backbone(stack, training=False)
        probs = self.head(feats, training=False).numpy()[0]
        prob  = float(probs[1])

        self._prob_hist.append(prob)
        smoothed = float(np.mean(self._prob_hist))

        if smoothed >= self.thr:
            self._alert_ctr = self.hold
        alert = self._alert_ctr > 0
        self._alert_ctr = max(0, self._alert_ctr - 1)
        return smoothed, alert

    def reset(self):
        self.flow_buf.clear()
        self._prob_hist.clear()
        self._alert_ctr = 0

# ══════════════════════════════════════════════════════════════════════════════
# ③ تدفق الحركة (مشترك بين الوضعين)
# ══════════════════════════════════════════════════════════════════════════════

def optical_flow(prev_gray: np.ndarray,
                 curr_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Farnebäck dense optical flow → (fx, fy) مُطبَّعتان [0,255]."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    def _norm(a):
        a = a - a.min();  mx = a.max()
        return (a / mx * 255).astype(np.float32) if mx > 0 else a.astype(np.float32)
    return _norm(flow[..., 0]), _norm(flow[..., 1])

# ══════════════════════════════════════════════════════════════════════════════
# ④ واجهة الشاشة
# ══════════════════════════════════════════════════════════════════════════════

def draw_frame(frame: np.ndarray,
               prob: float,
               alert: bool,
               fps: float,
               mode: str,
               threshold: float,
               info: dict,
               fx: Optional[np.ndarray],
               fy: Optional[np.ndarray]) -> np.ndarray:

    out = frame.copy()
    h, w = out.shape[:2]

    # ── صندوق محيط للجسم (vision mode) ─────────────────────────────────────
    if 'bbox' in info and info['bbox'] is not None:
        x, y, bw, bh = info['bbox']
        box_color = C_RED if alert else (C_ORANGE if prob > threshold * 0.7 else C_GREEN)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), box_color, 2)

    # ── شريط علوي ───────────────────────────────────────────────────────────
    cv2.rectangle(out, (0, 0), (w, 65), C_DARK, -1)

    # نص الحالة
    if alert:
        status_txt   = 'FALL DETECTED!'
        status_color = C_RED
    elif prob > threshold * 0.7:
        status_txt   = 'WARNING...'
        status_color = C_ORANGE
    else:
        status_txt   = 'Normal'
        status_color = C_GREEN

    cv2.putText(out, status_txt, (15, 44),
                FONT, 1.2, status_color, 2, cv2.LINE_AA)

    # شريط الاحتمال
    bx, by, bw2, bh2 = w - 185, 12, 160, 20
    cv2.rectangle(out, (bx - 1, by - 1), (bx + bw2 + 1, by + bh2 + 1), C_GRAY, 1)
    cv2.rectangle(out, (bx, by), (bx + bw2, by + bh2), (50, 50, 50), -1)
    fill  = int(bw2 * min(prob, 1.0))
    bc    = C_RED if prob > threshold else C_ORANGE if prob > threshold * 0.7 else C_GREEN
    if fill > 0:
        cv2.rectangle(out, (bx, by), (bx + fill, by + bh2), bc, -1)
    cv2.putText(out, f'{prob*100:.0f}%  (thr:{threshold*100:.0f}%)',
                (bx, by + bh2 + 14), FONT, 0.42, C_WHITE, 1, cv2.LINE_AA)

    # ── إطار تنبيه أحمر وامض ────────────────────────────────────────────────
    if alert:
        thick = 7
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), C_RED, thick)
        if int(time.time() * 2) % 2 == 0:
            tw, _ = cv2.getTextSize('!! FALL DETECTED !!', FONT, 1.0, 3)[0]
            tx = (w - tw) // 2
            cv2.putText(out, '!! FALL DETECTED !!',
                        (tx, h // 2), FONT, 1.0, C_RED, 3, cv2.LINE_AA)

    # ── شريط سفلي ───────────────────────────────────────────────────────────
    cv2.rectangle(out, (0, h - 38), (w, h), C_DARK, -1)
    cv2.putText(out, f'FPS:{fps:4.1f}', (8, h - 12),
                FONT, 0.48, C_WHITE, 1, cv2.LINE_AA)
    cv2.putText(out, f'Mode:{mode}', (105, h - 12),
                FONT, 0.48, C_WHITE, 1, cv2.LINE_AA)
    # ميزات vision mode
    if mode == 'vision':
        ar  = info.get('ar', 0)
        mag = info.get('mag', 0)
        cv2.putText(out, f'AR:{ar:.2f}  Mag:{mag:.2f}',
                    (230, h - 12), FONT, 0.44, C_GRAY, 1, cv2.LINE_AA)
    cv2.putText(out, 'Q:Quit S:Save R:Reset  +/-:Threshold',
                (w - 310, h - 12), FONT, 0.40, C_GRAY, 1, cv2.LINE_AA)

    # ── معاينة تدفق الحركة (زاوية يمنى سفلية) ───────────────────────────────
    if fx is not None and fy is not None:
        pw = 130
        fx_s = cv2.resize(fx.astype(np.uint8), (pw, pw))
        fy_s = cv2.resize(fy.astype(np.uint8), (pw, pw))
        fx_c = cv2.applyColorMap(fx_s, cv2.COLORMAP_JET)
        fy_c = cv2.applyColorMap(fy_s, cv2.COLORMAP_JET)
        preview = np.hstack([fx_c, fy_c])
        ph, pw2 = preview.shape[:2]
        y1 = h - 38 - ph;  x1 = w - pw2
        if y1 >= 65:
            cv2.addWeighted(out[y1:y1+ph, x1:x1+pw2], 0.3,
                            preview, 0.7, 0,
                            out[y1:y1+ph, x1:x1+pw2])
            cv2.putText(out, 'Flow X', (x1 + 4, y1 + 13),
                        FONT, 0.37, C_WHITE, 1)
            cv2.putText(out, 'Flow Y', (x1 + pw + 4, y1 + 13),
                        FONT, 0.37, C_WHITE, 1)

    return out

# ══════════════════════════════════════════════════════════════════════════════
# ⑤ الحلقة الرئيسية
# ══════════════════════════════════════════════════════════════════════════════

def run(cam: int = 0, mode: str = 'vision',
        vgg_path: Optional[str] = None,
        weights_path: Optional[str] = None,
        mean_path: Optional[str] = None,
        threshold: float = 0.55,
        save_dir: str = 'screenshots') -> None:

    os.makedirs(save_dir, exist_ok=True)

    # ── تهيئة المحرك ────────────────────────────────────────────────────────
    if mode == 'full':
        if not TF_OK:
            print('[ERR] TensorFlow غير مثبّت، لا يمكن استخدام الوضع full.')
            sys.exit(1)
        engine = VGGFallEngine(vgg_path, weights_path, mean_path,
                               threshold=threshold)
        if TF_OK:
            for gpu in tf.config.list_physical_devices('GPU'):
                tf.config.experimental.set_memory_growth(gpu, True)
    else:
        engine = VisionFallEngine(threshold=threshold)

    # ── فتح الكاميرا ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        print(f'[ERR] تعذّر فتح الكاميرا رقم {cam}. جرّب --cam 1')
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'[INFO] كاميرا {cam} مفتوحة: {real_w}×{real_h}')
    print(f'[INFO] الوضع: {mode}  |  العتبة: {threshold:.2f}')
    print('[INFO] اضغط Q أو ESC للإنهاء\n')

    prev_gray  = None
    fx = fy    = None
    prob       = 0.0
    alert      = False
    info: dict = {}

    frame_cnt  = 0
    t_fps      = time.time()
    fps        = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.03)
            continue

        frame_cnt += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── تدفق الحركة ─────────────────────────────────────────────────────
        if prev_gray is not None:
            fx, fy = optical_flow(prev_gray, gray)

            if mode == 'vision':
                prob, info = engine.process(frame, (fx, fy))
                alert = info['alert']

            else:   # full
                engine.push_flow(fx, fy)
                prob, alert = engine.predict()
                info = {}

        prev_gray = gray

        # ── FPS ─────────────────────────────────────────────────────────────
        if frame_cnt % 10 == 0:
            fps     = 10 / (time.time() - t_fps + 1e-9)
            t_fps   = time.time()

        # ── رسم ─────────────────────────────────────────────────────────────
        display = draw_frame(frame, prob, alert, fps,
                             mode, threshold, info, fx, fy)
        cv2.imshow('Fall Detection — Live Camera', display)

        # ── مفاتيح ──────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break

        elif key in (ord('s'), ord('S')):
            ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = os.path.join(save_dir, f'capture_{ts}.jpg')
            cv2.imwrite(path, display)
            print(f'[INFO] لقطة حُفظت: {path}')

        elif key in (ord('r'), ord('R')):
            engine.reset()
            fx = fy = None
            prob = 0.0;  alert = False;  info = {}
            print('[INFO] تمت إعادة التعيين.')

        elif key == ord('+'):
            threshold = min(threshold + 0.05, 0.95)
            if hasattr(engine, 'thr'):
                engine.thr = threshold
            print(f'[INFO] العتبة: {threshold:.2f}')

        elif key == ord('-'):
            threshold = max(threshold - 0.05, 0.10)
            if hasattr(engine, 'thr'):
                engine.thr = threshold
            print(f'[INFO] العتبة: {threshold:.2f}')

    cap.release()
    cv2.destroyAllWindows()
    print('[INFO] انتهى البرنامج.')

# ══════════════════════════════════════════════════════════════════════════════
# ⑥ نقطة الدخول
# ══════════════════════════════════════════════════════════════════════════════

def _parse():
    p = argparse.ArgumentParser(
        description='كشف السقوط المباشر عبر كاميرا اللابتوب',
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--cam',       type=int,   default=0,
                   help='رقم الكاميرا (افتراضي: 0)')
    p.add_argument('--mode',      choices=['vision', 'full'], default='vision',
                   help='vision = كلاسيكي بدون ملفات (افتراضي)\n'
                        'full   = VGG-16 مدرّب (يتطلب --vgg و --weights)')
    p.add_argument('--vgg',       default=None,
                   help='مسار أوزان VGG-16 .h5  (للوضع full)')
    p.add_argument('--weights',   default=None,
                   help='مسار أوزان المصنّف .h5  (للوضع full)')
    p.add_argument('--mean',      default=None,
                   help='مسار ملف المتوسط .npy   (للوضع full، اختياري)')
    p.add_argument('--threshold', type=float, default=0.55,
                   help='عتبة الكشف 0-1 (افتراضي: 0.55 للوضع vision)')
    p.add_argument('--save-dir',  default='screenshots',
                   help='مجلد حفظ اللقطات')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse()
    run(cam          = args.cam,
        mode         = args.mode,
        vgg_path     = args.vgg,
        weights_path = args.weights,
        mean_path    = args.mean,
        threshold    = args.threshold,
        save_dir     = args.save_dir)

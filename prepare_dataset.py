from pathlib import Path
import random
import shutil
import cv2
import numpy as np
import pandas as pd

# ================== 1. إعداد المسارات والثوابت ==================
ROOT = Path(".")
TRAIN_IMAGES_CSV = ROOT / "extracted_train" / "csvTrainImages 60k x 784.csv"
TRAIN_LABELS_CSV = ROOT / "csvTrainLabel 60k x 1.csv"
TEST_IMAGES_CSV = ROOT / "csvTestImages 10k x 784.csv"
TEST_LABELS_CSV = ROOT / "csvTestLabel 10k x 1.csv"

OUT_BASE = ROOT / "Task1_Deliverable"
KAGGLE_DIR = OUT_BASE / "01_kaggle_ahcd_upright"
HANDWRITTEN_DIR = OUT_BASE / "02_handwritten_cropped"
SPLITS_DIR = OUT_BASE / "03_final_dataset_splits"
ROBUSTNESS_DIR = OUT_BASE / "04_robustness_test_set"
FEEDBACK_DIR = OUT_BASE / "05_corrected_feedback"

CLASSES = [str(i) for i in range(10)]
IMG_SIZE = 28
SEED = 42

for base in [KAGGLE_DIR, HANDWRITTEN_DIR, ROBUSTNESS_DIR, FEEDBACK_DIR]:
    for c in CLASSES:
        (base / c).mkdir(parents=True, exist_ok=True)
for sp in ["train", "val", "test"]:
    for c in CLASSES:
        (SPLITS_DIR / sp / c).mkdir(parents=True, exist_ok=True)

# ================== 2. تجهيز بيانات Kaggle معدولة (.T) ==================
def export_kaggle():
    pairs = [
        (TRAIN_IMAGES_CSV, TRAIN_LABELS_CSV, "train"),
        (TEST_IMAGES_CSV, TEST_LABELS_CSV, "test"),
    ]
    total = 0
    for img_csv, lbl_csv, prefix in pairs:
        if not img_csv.exists():
            continue
        imgs = pd.read_csv(img_csv, header=None).to_numpy(dtype=np.uint8)
        lbls = pd.read_csv(lbl_csv, header=None).iloc[:, 0].to_numpy(dtype=int)
        for idx, (row, lbl) in enumerate(zip(imgs, lbls)):
            if 0 <= lbl <= 9:
                # .T ضرورية لتصحيح اتجاه صور AHCD
                digit_img = row.reshape(28, 28).T
                cv2.imwrite(str(KAGGLE_DIR / str(lbl) / f"ahcd_{prefix}_{idx:05d}.png"), digit_img)
                total += 1
    print(f"[1/4] تم استخراج {total} صورة من Kaggle AHCD بالاتجاه الصحيح.")

# ================== 3. قص وتطبيع الصور اليدوية بدقة ==================
def normalize_crop_to_28x28(crop_bin: np.ndarray, size: int = 28) -> np.ndarray:
    """توسيط الرقم المقصوص (بما في ذلك نقطة الصفر ٠ وحلقة الخمسة ٥) داخل إطار 28x28."""
    ys, xs = np.where(crop_bin > 0)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    tight = crop_bin[y0:y1, x0:x1]
    h, w = tight.shape

    # الحفاظ على الحجم الطبيعي للصفر (٠) حتى لا يتضخم بشكل مشوه
    max_dim = max(h, w)
    target_box = 10 if max_dim <= 18 else 20
    scale = target_box / float(max_dim)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    resized = cv2.resize(tight, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    off_x = (size - new_w) // 2
    off_y = (size - new_h) // 2
    canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized
    return canvas

# خريطة التصنيف الدقيقة لكل ورقة من الـ 7 أوراق حسب موقع (cx, cy)
SHEET_SPECS = {
    "IMG_20261208_182433~2_2.jpg": {
        "rows": [
            (95,  [4, 4, 3, 3, 2, 2, 0, 0, 1, 1]),
            (185, [4, 4, 3, 3, 2, 2, 0, 0, 1, 1]),
            (425, [8, 8, 9, 9, 7, 7, 6, 6, 5, 5]),
            (525, [8, 8, 9, 9, 7, 7, 6, 6, 5, 5]),
        ]
    },
    "IMG_20261208_182251~2_2.jpg": {
        "rows": [
            (85,  [4, 4, 3, 3, 2, 2, 1, 1, 0, 0]),
            (185, [4, 4, 3, 3, 2, 2, 1, 1, 0, 0]),
            (405, [9, 9, 8, 8, 7, 7, 6, 6, 5, 5]),
            (505, [9, 9, 8, 8, 7, 7, 6, 6, 5, 5]),
        ]
    },
    "IMG_20261208_182211~2_2.jpg": {
        "cols": [
            (175, [5, 4, 3, 2, 1, 0, 9, 8, 7, 6]),
            (335, [4, 3, 2, 1, 0, 9, 8, 7, 6, 5]),
            (495, [3, 2, 1, 0, 9, 8, 7, 6, 5, 4]),
            (630, [2, 1, 0, 5, 3, 4, 7, 6, 9, 8]),
            (800, [1, 0, 2, 3, 4, 5, 6, 7, 8, 9]),
            (945, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ]
    },
    "IMG_20261208_182019~2_2.jpg": {
        "cols": [
            (235, [3, 9, 8, 7, 6, 5, 2, 0]),
            (455, [7, 2, 5, 6, 8, 9, 1, 4]),
            (690, [8, 9, 1, 7, 6, 0, 4, 2]),
            (855, [0, 1, 2, 3, 4, 5, 6, 7]),
        ]
    },
    "IMG_20261208_181920~2_2.jpg": {
        "cols": [
            (115, [7, 8, 4, 3]),
            (325, [9, 2, 1, 0]),
            (475, [5, 7, 2, 9]),
            (615, [0, 3, 6, 8]),
            (800, [1, 4, 5, 7]),
        ]
    },
    "IMG_20261208_181832~2_2.jpg": {
        "rows": [
            (135, [1, 1, 8, 8]),
            (280, [1, 1, 8, 8]),
            (455, [2, 2, 0, 0]),
            (605, [2, 2, 0, 0]),
        ]
    },
    "IMG_20261208_181733~2_2.jpg": {
        "rows": [
            (105, [6, 6, 4, 4, 9, 9]),
            (265, [6, 6, 4, 4, 9, 9]),
            (410, [3, 3, 7, 7, 5, 5]),
            (545, [3, 3, 7, 7, 5, 5]),
        ]
    },
}

def crop_handwritten_sheets():
    saved_counts = {c: 0 for c in CLASSES}
    for fname, spec in SHEET_SPECS.items():
        fpath = ROOT / fname
        if not fpath.exists():
            continue
        img = cv2.imread(str(fpath))
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bg = cv2.GaussianBlur(gray, (51, 51), 0)
        norm = cv2.divide(gray, bg, scale=255)
        _, thresh = cv2.threshold(norm, 218, 255, cv2.THRESH_BINARY_INV)

        mx, my = int(w * 0.015), int(h * 0.015)
        thresh[:my, :] = thresh[-my:, :] = thresh[:, :mx] = thresh[:, -mx:] = 0

        dil = cv2.dilate(thresh, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
        contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if 4 <= bw <= 150 and 4 <= bh <= 150 and not (bw > 70 and bh < 15):
                boxes.append((x, y, bw, bh, x + bw / 2.0, y + bh / 2.0))

        if "rows" in spec:
            for ref_y, labels in spec["rows"]:
                row_boxes = [b for b in boxes if abs(b[5] - ref_y) < 55]
                row_boxes.sort(key=lambda b: b[4])
                for b, lbl in zip(row_boxes[:len(labels)], labels):
                    x, y, bw, bh, _, _ = b
                    pad = 4
                    crop = thresh[max(0, y - pad):min(h, y + bh + pad), max(0, x - pad):min(w, x + bw + pad)]
                    digit_28 = normalize_crop_to_28x28(crop, IMG_SIZE)
                    cls = str(lbl)
                    saved_counts[cls] += 1
                    cv2.imwrite(str(HANDWRITTEN_DIR / cls / f"hw_{cls}_{saved_counts[cls]:03d}.png"), digit_28)
        elif "cols" in spec:
            for ref_x, labels in spec["cols"]:
                col_boxes = [b for b in boxes if abs(b[4] - ref_x) < 65]
                col_boxes.sort(key=lambda b: b[5])
                for b, lbl in zip(col_boxes[:len(labels)], labels):
                    x, y, bw, bh, _, _ = b
                    pad = 4
                    crop = thresh[max(0, y - pad):min(h, y + bh + pad), max(0, x - pad):min(w, x + bw + pad)]
                    digit_28 = normalize_crop_to_28x28(crop, IMG_SIZE)
                    cls = str(lbl)
                    saved_counts[cls] += 1
                    cv2.imwrite(str(HANDWRITTEN_DIR / cls / f"hw_{cls}_{saved_counts[cls]:03d}.png"), digit_28)

    print(f"[2/4] تم قص وتصنيف {sum(saved_counts.values())} رقم يدوي بنجاح:", saved_counts)

# ================== 4. التقسيم (Train / Val / Test) + Robustness ==================
def split_and_build_robustness():
    rng = random.Random(SEED)
    for cls in CLASSES:
        items = []
        for src_dir, tag in [(KAGGLE_DIR, "ahcd"), (HANDWRITTEN_DIR, "hw")]:
            for p in sorted((src_dir / cls).glob("*.png")):
                items.append((p, tag))
        rng.shuffle(items)
        n = len(items)
        n_tr = int(n * 0.80)
        n_va = int(n * 0.10)
        splits = {
            "train": items[:n_tr],
            "val": items[n_tr:n_tr + n_va],
            "test": items[n_tr + n_va:],
        }
        for sp, sp_items in splits.items():
            for i, (src, tag) in enumerate(sp_items):
                shutil.copy2(src, SPLITS_DIR / sp / cls / f"{tag}_{cls}_{i:05d}.png")

        # توليد 30 عينة صعبة لكل رقم (مائلة / إضاءة ضعيفة / مشوشة) لاختبار المتانة
        test_samples = splits["test"][:30]
        for i, (src, _) in enumerate(test_samples):
            im = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if i % 3 == 0:  # ميلان Rotation +-15 deg
                angle = 15 if i % 2 == 0 else -15
                M = cv2.getRotationMatrix2D((14, 14), angle, 1.0)
                aug = cv2.warpAffine(im, M, (28, 28), borderValue=0)
            elif i % 3 == 1:  # إضاءة ضعيفة Low Contrast
                aug = np.clip(im * 0.45 + 25, 0, 255).astype(np.uint8)
            else:  # تشويش Gaussian Noise
                noise = np.random.RandomState(SEED + i).normal(0, 22, im.shape)
                aug = np.clip(im + noise, 0, 255).astype(np.uint8)
            cv2.imwrite(str(ROBUSTNESS_DIR / cls / f"robust_{cls}_{i:03d}.png"), aug)

    print("[3/4] تم بناء تقسيمات Train (80%) / Val (10%) / Test (10%) بنجاح.")
    print("[4/4] تم تجهيز 300 عينة اختبار صعبة (Robustness Test Set) بنجاح.")

if __name__ == "__main__":
    export_kaggle()
    crop_handwritten_sheets()
    split_and_build_robustness()
    print("\n✅ تم الانتهاء من Task 1 بالكامل داخل مجلد Task1_Deliverable!")
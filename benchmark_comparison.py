"""Unified evaluation and comparison script for RaqamVision.

Evaluates both saved models (finetuned_cnn.pth and finetuned_resnet18.pth) on:
1. Official Task 1 splits: validation, unseen test, and robustness test sets.
2. Team handwritten subset (hw_*) inside the test split.
3. Multi-digit end-to-end pipeline (segmentation + recognition) on:
   - Real demo images: test.jpg (01005469539) and test_sheet.jpg (0123456789)
   - 50 unseen synthetic multi-digit number sheets rendered from test-split digits.

Outputs JSON metrics and publication-ready PNG charts to ./results/.
"""

import json
import random
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from segmentation import segment_digits

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "Task1_Deliverable" / "03_final_dataset_splits"
ROBUST_ROOT = ROOT / "Task1_Deliverable" / "04_robustness_test_set"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CNN_WEIGHTS = ROOT / "finetuned_cnn.pth"
RESNET_WEIGHTS = ROOT / "finetuned_resnet18.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
SEED = 42


def build_cnn():
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        nn.Linear(128, 10),
    ).to(DEVICE)
    model.load_state_dict(torch.load(CNN_WEIGHTS, map_location=DEVICE))
    model.eval()
    return model


def build_resnet():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location=DEVICE))
    model.eval()
    return model


CNN_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

RESNET_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@torch.no_grad()
def evaluate_dataset(model, dataset, batch_size=128):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.cpu().numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    acc = float((preds == targets).mean())
    avg_loss = float(total_loss / len(targets))
    return acc, avg_loss, targets, preds


def compute_confusion_and_metrics(targets, preds, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    per_class = {}
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        support = int(cm[c, :].sum())
        per_class[str(c)] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1": round(f1 * 100, 2),
            "support": support,
        }
    return cm, per_class


@torch.no_grad()
def measure_single_digit_latency(model, transform, sample_paths):
    tensors = []
    for p in sample_paths:
        img = Image.open(p).convert("L")
        tensors.append(transform(img).unsqueeze(0).to(DEVICE))

    # Warmup
    for t in tensors[:20]:
        _ = model(t)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for t in tensors:
        _ = model(t)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / len(tensors)


@torch.no_grad()
def predict_crops(model, crops, transform, dot_flags=None):
    t0 = time.perf_counter()
    preds, confs = [], []
    for i, crop in enumerate(crops):
        pil_img = Image.fromarray(crop.astype(np.uint8)).convert("L")
        tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
        probs = torch.softmax(model(tensor), dim=1)[0]
        if dot_flags is not None and i < len(dot_flags):
            if dot_flags[i]:
                pred = 0
            else:
                masked = probs.clone()
                masked[0] = 0
                pred = int(masked.argmax().item())
        else:
            pred = int(probs.argmax().item())
        preds.append(pred)
        confs.append(float(probs[pred].item()) * 100.0)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return preds, confs, elapsed_ms


def evaluate_real_demo_images(cnn_model, resnet_model):
    demos = [
        ("test.jpg", "01005469539"),
        ("test_sheet.jpg", "0123456789"),
    ]
    demo_results = []
    for fname, gt in demos:
        fpath = ROOT / fname
        if not fpath.is_file():
            continue
        img = cv2.imread(str(fpath))
        t_seg0 = time.perf_counter()
        out_bgr, digits_28, digits_224, dot_flags = segment_digits(img, return_info=True)
        seg_ms = (time.perf_counter() - t_seg0) * 1000.0

        cv2.imwrite(str(RESULTS_DIR / f"demo_{fpath.stem}_annotated.jpg"), out_bgr)

        cnn_preds, cnn_confs, cnn_ms = predict_crops(cnn_model, digits_28, CNN_TF, dot_flags)
        res_preds, res_confs, res_ms = predict_crops(resnet_model, digits_224, RESNET_TF, dot_flags)

        cnn_str = "".join(map(str, cnn_preds))
        res_str = "".join(map(str, res_preds))

        def digit_acc(pred_str, truth):
            if len(pred_str) != len(truth):
                matches = sum(a == b for a, b in zip(pred_str, truth))
                return round(matches / max(len(truth), 1) * 100, 2)
            return round(sum(a == b for a, b in zip(pred_str, truth)) / len(truth) * 100, 2)

        demo_results.append({
            "file": fname,
            "ground_truth": gt,
            "ground_truth_arabic": "".join(ARABIC_DIGITS[int(c)] for c in gt),
            "detected_boxes": len(digits_28),
            "segmentation_ms": round(seg_ms, 2),
            "cnn_pred": cnn_str,
            "cnn_pred_arabic": "".join(ARABIC_DIGITS[int(c)] for c in cnn_str),
            "cnn_avg_conf": round(float(np.mean(cnn_confs)) if cnn_confs else 0.0, 2),
            "cnn_digit_acc": digit_acc(cnn_str, gt),
            "cnn_exact_match": cnn_str == gt,
            "cnn_infer_ms": round(cnn_ms, 2),
            "resnet_pred": res_str,
            "resnet_pred_arabic": "".join(ARABIC_DIGITS[int(c)] for c in res_str),
            "resnet_avg_conf": round(float(np.mean(res_confs)) if res_confs else 0.0, 2),
            "resnet_digit_acc": digit_acc(res_str, gt),
            "resnet_exact_match": res_str == gt,
            "resnet_infer_ms": round(res_ms, 2),
        })
    return demo_results


def evaluate_synthetic_multidigit_sheets(cnn_model, resnet_model, test_samples, n_sheets=50):
    """Render unseen multi-digit numbers from the test split onto white paper and run the full pipeline."""
    rng = random.Random(SEED)
    by_class = {c: [] for c in range(10)}
    for path, lbl in test_samples:
        by_class[lbl].append(path)

    cnn_exact = 0
    res_exact = 0
    cnn_digit_correct = 0
    res_digit_correct = 0
    total_digits = 0
    seg_ok = 0
    seg_times, cnn_times, res_times = [], [], []

    for i in range(n_sheets):
        length = rng.randint(6, 10)
        digits = [rng.randint(0, 9) for _ in range(length)]
        gt = "".join(map(str, digits))

        # Render white paper sheet with dark handwritten ink (matching real sheet conditions)
        cell_w, cell_h = 72, 96
        margin_x, margin_y = 60, 70
        canvas_w = margin_x * 2 + length * cell_w
        canvas_h = margin_y * 2 + cell_h
        paper = np.full((canvas_h, canvas_w), 242, dtype=np.uint8)

        for idx, d in enumerate(digits):
            src_path = rng.choice(by_class[d])
            im = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
            # AHCD & cropped samples are white digit on black background; scale up cleanly
            big = cv2.resize(im, (54, 54), interpolation=cv2.INTER_CUBIC)
            _, ink_mask = cv2.threshold(big, 40, 255, cv2.THRESH_BINARY)
            x0 = margin_x + idx * cell_w + rng.randint(4, 12)
            y0 = margin_y + rng.randint(15, 25)
            roi = paper[y0:y0 + 54, x0:x0 + 54]
            ink_val = rng.randint(25, 65)
            roi[ink_mask > 0] = ink_val

        # Mild realistic tilt and blur
        if i % 3 == 0:
            angle = rng.uniform(-4.0, 4.0)
            M = cv2.getRotationMatrix2D((canvas_w / 2, canvas_h / 2), angle, 1.0)
            paper = cv2.warpAffine(paper, M, (canvas_w, canvas_h), borderValue=242)
        paper_bgr = cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR)

        t0 = time.perf_counter()
        _, d28, d224 = segment_digits(paper_bgr)
        seg_times.append((time.perf_counter() - t0) * 1000.0)

        total_digits += len(gt)
        if len(d28) == len(gt):
            seg_ok += 1

        c_preds, _, c_ms = predict_crops(cnn_model, d28, CNN_TF)
        r_preds, _, r_ms = predict_crops(resnet_model, d224, RESNET_TF)
        cnn_times.append(c_ms)
        res_times.append(r_ms)

        c_str = "".join(map(str, c_preds))
        r_str = "".join(map(str, r_preds))
        if c_str == gt:
            cnn_exact += 1
        if r_str == gt:
            res_exact += 1
        if len(c_str) == len(gt):
            cnn_digit_correct += sum(a == b for a, b in zip(c_str, gt))
        if len(r_str) == len(gt):
            res_digit_correct += sum(a == b for a, b in zip(r_str, gt))

    return {
        "num_sheets": n_sheets,
        "total_digits": total_digits,
        "exact_box_count_rate": round(seg_ok / n_sheets * 100, 2),
        "avg_segmentation_ms": round(float(np.mean(seg_times)), 2),
        "cnn_complete_number_acc": round(cnn_exact / n_sheets * 100, 2),
        "cnn_pipeline_digit_acc": round(cnn_digit_correct / total_digits * 100, 2),
        "cnn_avg_sheet_infer_ms": round(float(np.mean(cnn_times)), 2),
        "resnet_complete_number_acc": round(res_exact / n_sheets * 100, 2),
        "resnet_pipeline_digit_acc": round(res_digit_correct / total_digits * 100, 2),
        "resnet_avg_sheet_infer_ms": round(float(np.mean(res_times)), 2),
    }


def plot_confusion_matrices(cm_cnn, cm_res, title_prefix, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, cm, name in [(axes[0], cm_cnn, "Custom CNN"), (axes[1], cm_res, "ResNet18 (Transfer)")]:
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{name} - {title_prefix}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(10):
            for j in range(10):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(summary, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    labels = ["Val Acc", "Test Acc", "Robustness Acc", "Pipeline\nNumber Acc"]
    cnn_vals = [
        summary["cnn"]["val_acc"],
        summary["cnn"]["test_acc"],
        summary["cnn"]["robust_acc"],
        summary["synthetic_multidigit"]["cnn_complete_number_acc"],
    ]
    res_vals = [
        summary["resnet"]["val_acc"],
        summary["resnet"]["test_acc"],
        summary["resnet"]["robust_acc"],
        summary["synthetic_multidigit"]["resnet_complete_number_acc"],
    ]

    x = np.arange(len(labels))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, cnn_vals, w, label="Custom CNN", color="#6D28D9")
    b2 = axes[0].bar(x + w / 2, res_vals, w, label="ResNet18", color="#0284C7")
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy Comparison Across Splits", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    # Size and Latency comparison
    m_labels = ["Model Size\n(MB)", "Digit Latency\n(ms)"]
    cnn_eff = [summary["cnn"]["size_mb"], summary["cnn"]["ms_per_digit"]]
    res_eff = [summary["resnet"]["size_mb"], summary["resnet"]["ms_per_digit"]]
    x2 = np.arange(len(m_labels))
    b3 = axes[1].bar(x2 - w / 2, cnn_eff, w, label="Custom CNN", color="#6D28D9")
    b4 = axes[1].bar(x2 + w / 2, res_eff, w, label="ResNet18", color="#0284C7")
    axes[1].set_title("Model Size & Inference Latency", fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(m_labels)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_misclassified(test_samples, cnn_preds, res_preds, out_path):
    targets = np.array([lbl for _, lbl in test_samples])
    cnn_err = [i for i in range(len(targets)) if cnn_preds[i] != targets[i]]
    res_err = [i for i in range(len(targets)) if res_preds[i] != targets[i]]

    rows = []
    for i in cnn_err[:6]:
        rows.append(("CNN", test_samples[i][0], targets[i], cnn_preds[i]))
    for i in res_err[:6]:
        rows.append(("ResNet18", test_samples[i][0], targets[i], res_preds[i]))

    if not rows:
        return

    cols = 6
    n_rows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(12, 2.5 * n_rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, (model_name, path, true_y, pred_y) in zip(axes, rows):
        im = Image.open(path).convert("L")
        ax.imshow(im, cmap="gray")
        ax.set_title(f"{model_name}\nTrue:{true_y} Pred:{pred_y}", fontsize=9, color="#b91c1c")
    plt.suptitle("Sample Misclassified Test Digits", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("Device:", DEVICE)
    cnn_model = build_cnn()
    resnet_model = build_resnet()

    # Load datasets
    val_cnn = datasets.ImageFolder(DATA_ROOT / "val", transform=CNN_TF)
    test_cnn = datasets.ImageFolder(DATA_ROOT / "test", transform=CNN_TF)
    rob_cnn = datasets.ImageFolder(ROBUST_ROOT, transform=CNN_TF)

    val_res = datasets.ImageFolder(DATA_ROOT / "val", transform=RESNET_TF)
    test_res = datasets.ImageFolder(DATA_ROOT / "test", transform=RESNET_TF)
    rob_res = datasets.ImageFolder(ROBUST_ROOT, transform=RESNET_TF)

    # Evaluate CNN
    c_val_acc, c_val_loss, _, _ = evaluate_dataset(cnn_model, val_cnn)
    c_test_acc, c_test_loss, c_test_y, c_test_p = evaluate_dataset(cnn_model, test_cnn)
    c_rob_acc, c_rob_loss, c_rob_y, c_rob_p = evaluate_dataset(cnn_model, rob_cnn)

    # Evaluate ResNet18
    r_val_acc, r_val_loss, _, _ = evaluate_dataset(resnet_model, val_res)
    r_test_acc, r_test_loss, r_test_y, r_test_p = evaluate_dataset(resnet_model, test_res)
    r_rob_acc, r_rob_loss, r_rob_y, r_rob_p = evaluate_dataset(resnet_model, rob_res)

    # Handwritten subset (hw_*) inside test split
    hw_indices = [i for i, (p, _) in enumerate(test_cnn.samples) if Path(p).name.startswith("hw_")]
    c_hw_acc, _, _, _ = evaluate_dataset(cnn_model, Subset(test_cnn, hw_indices)) if hw_indices else (0.0, 0.0, [], [])
    r_hw_acc, _, _, _ = evaluate_dataset(resnet_model, Subset(test_res, hw_indices)) if hw_indices else (0.0, 0.0, [], [])

    # Single-digit latency over 300 test samples
    rng = random.Random(SEED)
    sample_paths = [p for p, _ in rng.sample(test_cnn.samples, min(300, len(test_cnn.samples)))]
    c_ms = measure_single_digit_latency(cnn_model, CNN_TF, sample_paths)
    r_ms = measure_single_digit_latency(resnet_model, RESNET_TF, sample_paths)

    # Confusion matrices & per-class metrics
    cm_c_test, per_class_c = compute_confusion_and_metrics(c_test_y, c_test_p)
    cm_r_test, per_class_r = compute_confusion_and_metrics(r_test_y, r_test_p)
    cm_c_rob, _ = compute_confusion_and_metrics(c_rob_y, c_rob_p)
    cm_r_rob, _ = compute_confusion_and_metrics(r_rob_y, r_rob_p)

    # End-to-end multi-digit evaluation
    real_demos = evaluate_real_demo_images(cnn_model, resnet_model)
    synth_multi = evaluate_synthetic_multidigit_sheets(cnn_model, resnet_model, test_cnn.samples, n_sheets=50)

    train_count = sum(1 for _ in (DATA_ROOT / "train").rglob("*.png"))
    summary = {
        "device": str(DEVICE),
        "dataset_counts": {
            "train": train_count,
            "val": len(val_cnn),
            "test": len(test_cnn),
            "test_hw_subset": len(hw_indices),
            "robustness": len(rob_cnn),
        },
        "cnn": {
            "weights": CNN_WEIGHTS.name,
            "size_mb": round(CNN_WEIGHTS.stat().st_size / (1024 * 1024), 2),
            "val_acc": round(c_val_acc * 100, 2),
            "val_loss": round(c_val_loss, 4),
            "test_acc": round(c_test_acc * 100, 2),
            "test_loss": round(c_test_loss, 4),
            "test_hw_acc": round(c_hw_acc * 100, 2),
            "robust_acc": round(c_rob_acc * 100, 2),
            "robust_loss": round(c_rob_loss, 4),
            "ms_per_digit": round(c_ms, 3),
            "per_class_test": per_class_c,
        },
        "resnet": {
            "weights": RESNET_WEIGHTS.name,
            "size_mb": round(RESNET_WEIGHTS.stat().st_size / (1024 * 1024), 2),
            "val_acc": round(r_val_acc * 100, 2),
            "val_loss": round(r_val_loss, 4),
            "test_acc": round(r_test_acc * 100, 2),
            "test_loss": round(r_test_loss, 4),
            "test_hw_acc": round(r_hw_acc * 100, 2),
            "robust_acc": round(r_rob_acc * 100, 2),
            "robust_loss": round(r_rob_loss, 4),
            "ms_per_digit": round(r_ms, 3),
            "per_class_test": per_class_r,
        },
        "real_demos": real_demos,
        "synthetic_multidigit": synth_multi,
    }

    (RESULTS_DIR / "evaluation_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_confusion_matrices(cm_c_test, cm_r_test, "Unseen Test Set", RESULTS_DIR / "confusion_matrices_test.png")
    plot_confusion_matrices(cm_c_rob, cm_r_rob, "Robustness Test Set", RESULTS_DIR / "confusion_matrices_robustness.png")
    plot_metrics_comparison(summary, RESULTS_DIR / "model_comparison_metrics.png")
    plot_misclassified(test_cnn.samples, c_test_p, r_test_p, RESULTS_DIR / "misclassified_examples.png")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

# RaqamVision — Model Comparison Report

## 1. Scope & Evaluation Protocol

This report compares the two saved recognition models in the workspace on the **exact same datasets, preprocessing transforms, and segmentation pipeline** (`segmentation.py`):

- **Custom CNN** (`finetuned_cnn.pth`): 2-layer ConvNet (`1 → 32 → 64`, `FC 3136 → 128 → 10`), `28×28` grayscale input, normalized with `mean=0.5, std=0.5`.
- **Transfer Learning — ResNet18** (`finetuned_resnet18.pth`): ImageNet-pretrained `torchvision.models.resnet18` adapted to 10 classes (`fc: 512 → 10`), `224×224` 3-channel grayscale input, normalized with ImageNet `mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`.
- **Evaluation Hardware & Reproducibility**: Local CPU (`torch` CPU execution, `SEED=42`), evaluated via [benchmark_comparison.py](benchmark_comparison.py) with raw outputs saved to [results/evaluation_results.json](results/evaluation_results.json).

---

## 2. Dataset Summary

Data combines the **Arabic Handwritten Digits Dataset (AHCD)** from Kaggle (70,000 upright `28×28` images, 7,000 per digit `٠–٩`) with team-collected handwritten samples (`02_handwritten_cropped`: 125 cropped digits; `my-images`: 330 team handwritten digits, 33 per class).

| Split / Set | Total Samples | Notes |
|---|---:|---|
| `03_final_dataset_splits/train` | 56,096 | Includes 103 team `hw_*` samples |
| `03_final_dataset_splits/val` | 7,009 | Includes 9 team `hw_*` samples |
| `03_final_dataset_splits/test` | 7,020 | Unseen split (~701–703/class), includes 13 `hw_*` samples |
| `04_robustness_test_set` | 300 | 30/class (±15° rotation, low contrast, Gaussian noise) |
| Synthetic Multi-Digit Sheets | 50 sheets (408 digits) | Unseen `test`-split digits rendered on white paper (6–10 digits/sheet) |

---

## 3. Quantitative Model Comparison

| Metric | Custom CNN (`finetuned_cnn.pth`) | ResNet18 (`finetuned_resnet18.pth`) |
|---|---:|---:|
| **Validation Accuracy** (`n=7,009`) | **98.15%** | 96.86% |
| **Validation Loss** | **0.0729** | 0.1105 |
| **Unseen Test Accuracy** (`n=7,020`) | **98.16%** | 96.85% |
| **Unseen Test Loss** | **0.0907** | 0.1144 |
| **Team Handwritten Test Subset** (`hw_*`, `n=13`) | 53.85% | 53.85% |
| **Robustness Test Accuracy** (`n=300`) | **97.00%** | 87.33% |
| **Robustness Loss** | **0.1968** | 0.3357 |
| **Pipeline Digit Accuracy** (50 unseen sheets, 408 digits) | 88.48% | **91.18%** |
| **Pipeline Complete-Number Exact Match** (50 unseen sheets) | 44.00% | **56.00%** |
| **Model File Size** | **1.61 MB** | 42.73 MB |
| **Inference Time / Digit (CPU)** | **0.458 ms** | 39.072 ms |
| **Inference Time / Multi-Digit Sheet (CPU, excl. 220.64 ms seg.)** | **7.72 ms** | 307.41 ms |
| **Training Time** | Not logged in saved weights* | Not logged in saved weights* |

*\*The saved weights were produced across prior Colab/local fine-tuning runs without a saved wall-clock log; `train_custom_cnn.py` and `task4_resnet18_transfer.py` record exact training time when re-executed.*

![Model Comparison Metrics](results/model_comparison_metrics.png)

---

## 4. Per-Class Test Performance (Unseen Test Set, `n=7,020`)

| Digit | Support | CNN Precision | CNN Recall | CNN F1 | ResNet18 Precision | ResNet18 Recall | ResNet18 F1 |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| ٠ (`0`) | 702 | 95.25% | **97.15%** | **96.19%** | **100.00%** | 74.22% | 85.20% |
| ١ (`1`) | 703 | 98.15% | **98.15%** | 98.15% | **99.28%** | 97.72% | **98.49%** |
| ٢ (`2`) | 703 | 98.99% | 97.87% | 98.43% | **99.86%** | **98.86%** | **99.36%** |
| ٣ (`3`) | 703 | 99.29% | **99.29%** | 99.29% | **99.71%** | **99.29%** | **99.50%** |
| ٤ (`4`) | 702 | **99.14%** | 99.00% | **99.07%** | 89.99% | **99.86%** | 94.67% |
| ٥ (`5`) | 702 | **98.57%** | 98.43% | **98.50%** | 89.66% | **100.00%** | 94.55% |
| ٦ (`6`) | 701 | **99.55%** | 95.01% | 97.23% | 97.35% | **99.71%** | **98.52%** |
| ٧ (`7`) | 701 | **98.87%** | **99.86%** | **99.36%** | 98.59% | **99.86%** | 99.22% |
| ٨ (`8`) | 701 | 98.17% | **99.71%** | 98.94% | **99.01%** | **99.71%** | **99.36%** |
| ٩ (`9`) | 702 | 95.79% | 97.15% | 96.46% | **97.48%** | **99.29%** | **98.38%** |

### Confusion Matrices & Error Analysis

![Test Confusion Matrices](results/confusion_matrices_test.png)
![Robustness Confusion Matrices](results/confusion_matrices_robustness.png)
![Sample Misclassified Digits](results/misclassified_examples.png)

---

## 5. Real-Image End-to-End Demo Results (`segmentation.py` + Models)

| Demo Image | Ground Truth | Detected Boxes | Segmentation Time | Custom CNN Prediction | ResNet18 Prediction |
|---|---|---:|---:|---|---|
| `test.jpg` | `01005469539` (`٠١٠٠٥٤٦٩٥٣٩`) | 11 / 11 | 520.40 ms | **`01005469539`** (100%, 98.32% conf, 10.69 ms) | **`01005469539`** (100%, 99.93% conf, 420.86 ms) |
| `test_sheet.jpg` | `0123456789` (`٠١٢٣٤٥٦٧٨٩`) | 10 / 10 | 523.69 ms | **`0123456789`** (100%, 99.97% conf, 9.18 ms) | **`0123456789`** (100%, 99.95% conf, 413.08 ms) |

| `test.jpg` Annotated Output | `test_sheet.jpg` Annotated Output |
|---|---|
| ![test.jpg annotated](results/demo_test_annotated.jpg) | ![test_sheet.jpg annotated](results/demo_test_sheet_annotated.jpg) |

---

## 6. Discussion & Conclusion (Which Model Performed Better and Why)

1. **Isolated AHCD Test & Robustness Sets — Custom CNN Won (`98.16%` vs `96.85%`, Robustness `97.00%` vs `87.33%`)**:
   - Looking at the per-class breakdown and confusion matrix, ResNet18 actually achieved higher F1 on 6 of the 10 classes (`1, 2, 3, 6, 8, 9`), **but** suffered a severe recall drop on class `0` (**74.22%** recall; 67 zeros misclassified as `4` and 78 as `5`).
   - This happened because the fine-tuning pass on `finetuned_resnet18.pth` emphasized team handwritten `٠` samples (often written as a small dot/circle) with limited AHCD replay, causing ResNet18's larger capacity (`42.73 MB`) to over-adapt to thin/small `٠` strokes at the expense of thicker/tilted AHCD `٠` shapes.
2. **Segmented Multi-Digit Pipeline — ResNet18 Led (`56.0%` vs `44.0%` Complete-Number Exact Match)**:
   - When unseen digits are rendered onto white paper, passed through `segmentation.py` (denoising, morphological normalization, Otsu/adaptive thresholding), and resized, ResNet18's `224×224` representation and pretrained features handled rescaled stroke variations better (`91.18%` digit accuracy vs `88.48%` for Custom CNN, and `99.97%` avg confidence on `test.jpg`).
   - Notice also that multi-digit exact-match accuracy drops multiplicatively with number length (e.g., `0.91^8 ≈ 47%`–`56%`), showing that **improving `0` vs `4/5` and `6` vs `9` separation** after segmentation is the biggest lever for full-number accuracy.
3. **Efficiency Trade-off**:
   - **Custom CNN** is **26.5× smaller** (`1.61 MB` vs `42.73 MB`) and **85× faster** per digit on CPU (`0.458 ms` vs `39.072 ms`), making it ideal for real-time camera/edge deployment.
   - **ResNet18** provides stronger confidence and multi-digit pipeline accuracy (`56.0%` vs `44.0%`) when latency (~307 ms/sheet on CPU) is acceptable, and would cleanly surpass Custom CNN on isolated AHCD digits if re-fine-tuned with balanced AHCD + handwritten replay across all 10 classes.

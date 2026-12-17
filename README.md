# RaqamVision — Arabic-Indic Handwritten Number Recognition

RaqamVision is a computer-vision and deep-learning application that segments and recognizes multi-digit handwritten Arabic-Indic numbers (**٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩**) from uploaded photos or a live camera feed, and compares a **Custom CNN** against a **Transfer Learning ResNet18** model.

---

## 1. Project Structure

| File / Folder | Purpose |
|---|---|
| `app.py` | Streamlit web application (Image Upload + Live Camera, bounding-box preview, side-by-side model comparison) |
| `segmentation.py` | OpenCV preprocessing and digit segmentation (`segment_digits`) producing centered `28×28` and `224×224` crops |
| `finetuned_cnn.pth` | Saved Custom CNN weights (`1.61 MB`) |
| `finetuned_resnet18.pth` | Saved fine-tuned ResNet18 weights (`42.73 MB`) |
| `train_custom_cnn.py` | Clean local training script for the Custom CNN on `Task1_Deliverable` |
| `task4_resnet18_transfer.py` | Transfer Learning (ResNet18) training & evaluation script |
| `benchmark_comparison.py` | Unified local benchmark evaluating both models on `val`, `test`, `robustness`, demo sheets, and 50 multi-digit sheets |
| `evaluate_models.py` | Quick CLI diagnostic to run both models on any image path(s) |
| `prepare_dataset.py` | Dataset extraction, handwritten sheet cropping, train/val/test splitting, and robustness generation |
| `dataset_manifest.py` / `dataset_manifest.csv` | Dataset inventory & per-class file counts |
| `COMPARISON_REPORT.md` | Full quantitative & visual comparison report between Custom CNN and ResNet18 |
| `results/` | Generated evaluation JSON, confusion matrices, accuracy/latency bar charts, misclassified samples, and annotated demo outputs |
| `my-images/` | 330 team-collected handwritten digit samples (33 per class `0–9`) |
| `Task1_Deliverable/` | Full 70,000-image AHCD dataset + cropped handwritten samples + `train`/`val`/`test` splits + robustness test set |
| `test.jpg`, `test_sheet.jpg` | Real handwritten demo photos (`٠١٠٠٥٤٦٩٥٣٩` and `٠١٢٣٤٥٦٧٨٩`) |
| `logo.png` | Application header logo |
| `requirements.txt` | Python dependencies |

---

## 2. Dataset & Pre-trained Model Sources

- **Base Dataset**: **AHCD (Arabic Handwritten Digits Dataset)** — Kaggle (`mloey1/ahcd1`, 60,000 train + 10,000 test `28×28` grayscale images across digits `0–9`), transposed upright (`.T`) in `Task1_Deliverable/01_kaggle_ahcd_upright`.
- **Team Handwritten Samples**:
  - `Task1_Deliverable/02_handwritten_cropped/`: 125 cropped real-paper digits merged into `03_final_dataset_splits`.
  - `my-images/`: 330 additional handwritten digit images (33 per class `0–9`).
- **Combined Splits (`Task1_Deliverable/03_final_dataset_splits`)**:
  - `train`: **56,096** images (`80%`)
  - `val`: **7,009** images (`10%`)
  - `test`: **7,020** images (`10%`, unseen)
  - `04_robustness_test_set`: **300** images (`30/class` with ±15° rotation, low contrast, and Gaussian noise)
- **Pre-trained Model**: `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` (ImageNet-1K pretrained weights), final `fc` layer adapted from 1000 to 10 classes.

---

## 3. Installation

Requirements are listed in `requirements.txt` (`streamlit>=1.30`, `opencv-python>=4.8`, `numpy>=1.24`, `Pillow>=10`, `torch>=2.0`, `torchvision>=0.15`, `matplotlib>=3.7`).

On Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

---

## 4. Running the Application & Reproducing Experiments

### Launch the Streamlit Web App (Upload & Live Camera)

```powershell
streamlit run app.py
```

### Run the Unified Model Comparison Benchmark

```powershell
python benchmark_comparison.py
```

This evaluates both `finetuned_cnn.pth` and `finetuned_resnet18.pth` on the same `val`, `test`, `robustness`, demo photos, and 50 unseen multi-digit sheets, and writes metrics and charts into `results/`.

### Quick Inference on Specific Demo Images

```powershell
python evaluate_models.py test.jpg test_sheet.jpg
```

### Re-train Models From Scratch (Optional)

```powershell
python train_custom_cnn.py
python task4_resnet18_transfer.py
```

---

## 5. Summary of Results

Full tables, confusion matrices, and discussion are in [`COMPARISON_REPORT.md`](COMPARISON_REPORT.md).

| Metric | Custom CNN | ResNet18 (Transfer) |
|---|---:|---:|
| Unseen Test Accuracy (`n=7,020`) | **98.16%** | 96.85% |
| Robustness Accuracy (`n=300`) | **97.00%** | 87.33% |
| Multi-Digit Pipeline Exact Match (50 unseen sheets) | 44.00% | **56.00%** |
| Model Size | **1.61 MB** | 42.73 MB |
| CPU Inference Latency / Digit | **0.458 ms** | 39.072 ms |

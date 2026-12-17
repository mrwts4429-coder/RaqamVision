# RaqamVision - Task 4: Transfer Learning (ResNet18)
# Run the steps in order, top to bottom. Runtime should be CUDA / GPU if available.
# Before running step 2: make sure `Task1_Deliverable.zip` is in the same directory.

# ======================================================================
# 1. Setup
# ======================================================================
import os, time, glob, random, zipfile
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from PIL import Image
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)   # prints: cuda if GPU is available

# ======================================================================
# 2. Unzip the Task 1 dataset
# ======================================================================
ZIP = "Task1_Deliverable.zip"
assert os.path.exists(ZIP), "Place Task1_Deliverable.zip in the working directory before running this script."
size_mb = os.path.getsize(ZIP) / 1e6
print(f"zip size: {size_mb:.1f} MB")            # should be about 82 MB
assert size_mb > 80, "Upload is incomplete (file too small). Delete it and upload again."

DATA_ROOT = "Task1_Deliverable/03_final_dataset_splits"
ROBUST_ROOT = "Task1_Deliverable/04_robustness_test_set"
if not os.path.exists(f"{DATA_ROOT}/train"):
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(".")
print("dataset folder exists:", os.path.exists(f"{DATA_ROOT}/train"))   # must print: True

# ======================================================================
# 3. Transforms (RGB, 224x224, ImageNet normalization)
# ======================================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
eval_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
print("Transforms ready")

# ======================================================================
# 4. Data loaders (Task 1 folders: train / val / test)
# ======================================================================
train_ds = datasets.ImageFolder(f"{DATA_ROOT}/train", transform=train_tf)
val_ds   = datasets.ImageFolder(f"{DATA_ROOT}/val",   transform=eval_tf)
test_ds  = datasets.ImageFolder(f"{DATA_ROOT}/test",  transform=eval_tf)
print(train_ds.classes, len(train_ds), len(val_ds), len(test_ds))

def count_hw(ds):
    return sum(os.path.basename(p).startswith("hw_") for p, _ in ds.samples)
print("team handwritten (hw_) -> train:", count_hw(train_ds), "| val:", count_hw(val_ds), "| test:", count_hw(test_ds))

BATCH_SIZE = 64
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
xb, yb = next(iter(train_loader))
print(xb.shape)   # must print: torch.Size([64, 3, 224, 224])

# ======================================================================
# 5. Model: ResNet18 (pretrained), last layer -> 10 classes
# ======================================================================
def build_model(name="resnet18", num_classes=10):
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(name)
    return model.to(device)

MODEL_NAME = "resnet18"
model = build_model(MODEL_NAME)
print(model.fc)   # out_features=10

# ======================================================================
# 6. Train and validate (about 15-25 min on T4 GPU)
# ======================================================================
def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n

EPOCHS = 5
SAVE_PATH = "best_transfer_model.pth"
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
best_acc, best_loss, best_epoch = 0.0, None, 0

t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
    va_loss, va_acc = run_epoch(model, val_loader, criterion)
    saved = ""
    if va_acc > best_acc:
        best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
        torch.save(model.state_dict(), SAVE_PATH)
        saved = "  <-- saved"
    print(f"Epoch {epoch}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
          f"| val loss {va_loss:.4f} acc {va_acc:.4f}{saved}")

total = time.time() - t0
size_mb = os.path.getsize(SAVE_PATH) / (1024 * 1024)
print(f"\nModel: {MODEL_NAME}")
print(f"Total training time: {total/60:.2f} min ({total:.1f} s)")
print(f"Best val accuracy: {best_acc:.4f} (epoch {best_epoch}) | val loss at best: {best_loss:.4f}")
print(f"Model file size: {size_mb:.2f} MB")

# ======================================================================
# 7. Unified predict function (for the Streamlit app)
# ======================================================================
def load_trained_model(weights_path=SAVE_PATH, name=MODEL_NAME):
    m = build_model(name)
    m.load_state_dict(torch.load(weights_path, map_location=device))
    return m.eval()

@torch.no_grad()
def predict_digit(image, model, invert=False):
    """
    image : PIL.Image | np.ndarray | str (path) -- one cropped digit (white digit on black background)
    invert: True if the crop is dark ink on a light background
    returns: (predicted_digit, confidence)
    """
    if isinstance(image, str):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    image = image.convert("L")
    if invert:
        image = Image.eval(image, lambda p: 255 - p)
    x = eval_tf(image).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0]
    conf, pred = probs.max(0)
    return int(pred.item()), float(conf.item())

best_model = load_trained_model()
p, lbl = test_ds.samples[0]
print(predict_digit(p, best_model), "| True:", test_ds.classes[lbl])

# ======================================================================
# 8. Final numbers: Validation / Test / Robustness (best saved model)
# ======================================================================
va_loss, va_acc = run_epoch(best_model, val_loader, criterion)
te_loss, te_acc = run_epoch(best_model, test_loader, criterion)

robust_ds = datasets.ImageFolder(ROBUST_ROOT, transform=eval_tf)
robust_loader = DataLoader(robust_ds, batch_size=256, shuffle=False)
ro_loss, ro_acc = run_epoch(best_model, robust_loader, criterion)

print(f"Validation Accuracy: {va_acc*100:.2f}% (loss {va_loss:.4f})")
print(f"Test Accuracy:       {te_acc*100:.2f}% (loss {te_loss:.4f})")
print(f"Robustness Accuracy: {ro_acc*100:.2f}% (n={len(robust_ds)})")

hw_idx = [i for i, (p, _) in enumerate(test_ds.samples) if os.path.basename(p).startswith("hw_")]
if hw_idx:
    hw_loader = DataLoader(Subset(test_ds, hw_idx), batch_size=64, shuffle=False)
    _, hw_acc = run_epoch(best_model, hw_loader, criterion)
    print(f"Team handwritten (test split only): {hw_acc*100:.2f}% (n={len(hw_idx)}, small sample)")

# ======================================================================
# 9. (Colab only) Download the trained weights
# ======================================================================
# from google.colab import files
# files.download("best_transfer_model.pth")

# ======================================================================
# 10. (Optional) Test on a full sheet of the team's handwriting
# ======================================================================
import cv2

def crop_digits(path, margin=20):
    g = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)[margin:-margin, margin:-margin]
    diff = cv2.subtract(cv2.medianBlur(g, 51), g)          # ink = darker than paper
    _, bw = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    ink = cv2.dilate(bw, np.ones((3, 3), np.uint8))        # thicken thin strokes
    grp = cv2.dilate(bw, np.ones((11, 11), np.uint8))      # group strokes of one digit
    n, lab, st, _ = cv2.connectedComponentsWithStats(grp)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 300 or max(w, h) < 25:                      # skip specks
            continue
        s = int(max(w, h) * 1.35)                          # square + padding
        sq = np.zeros((s, s), np.uint8)
        sq[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = ink[y:y+h, x:x+w]
        out.append((y, x, cv2.resize(sq, (28, 28), interpolation=cv2.INTER_AREA)))
    out.sort(key=lambda t: (t[0] // 120, t[1]))            # rows, then left to right
    return [o[2] for o in out]

# Example local usage (replace with your image path):
# sheet = "test_sheet.jpg"
# crops = crop_digits(sheet)
# print("digits found:", len(crops))
# cols = 6
# rows = (len(crops) + cols - 1) // cols
# fig, axs = plt.subplots(rows, cols, figsize=(2*cols, 2.3*rows))
# for ax in np.array(axs).flatten():
#     ax.axis("off")
# for ax, c in zip(np.array(axs).flatten(), crops):
#     p, conf = predict_digit(c, best_model, invert=False)
#     ax.imshow(c, cmap="gray"); ax.set_title(f"{p} ({conf:.2f})")
# plt.tight_layout(); plt.show()

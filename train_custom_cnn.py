"""Local reproducible training script for the Custom CNN on Task1_Deliverable.

Clean local equivalent of the Colab Custom CNN script (no Colab-only commands).
Trains on Task1_Deliverable/03_final_dataset_splits and evaluates on val, test,
and robustness sets while recording training time, loss, and model file size.
"""

import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "Task1_Deliverable" / "03_final_dataset_splits"
ROBUST_ROOT = ROOT / "Task1_Deliverable" / "04_robustness_test_set"
SAVE_PATH = ROOT / "custom_cnn_baseline.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def build_custom_cnn(num_classes=10):
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        nn.Linear(128, num_classes),
    ).to(DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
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


def main():
    print("Device:", DEVICE)
    train_ds = datasets.ImageFolder(DATA_ROOT / "train", transform=TF)
    val_ds = datasets.ImageFolder(DATA_ROOT / "val", transform=TF)
    test_ds = datasets.ImageFolder(DATA_ROOT / "test", transform=TF)
    robust_ds = datasets.ImageFolder(ROBUST_ROOT, transform=TF)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    robust_loader = DataLoader(robust_ds, batch_size=256, shuffle=False)

    model = build_custom_cnn()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 6
    best_acc = 0.0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        saved = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), SAVE_PATH)
            saved = " <-- saved"
        print(
            f"Epoch {epoch}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc*100:.2f}% "
            f"| val loss {va_loss:.4f} acc {va_acc*100:.2f}%{saved}"
        )

    elapsed = time.time() - t0
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    te_loss, te_acc = run_epoch(model, test_loader, criterion)
    ro_loss, ro_acc = run_epoch(model, robust_loader, criterion)
    size_mb = SAVE_PATH.stat().st_size / (1024 * 1024)

    print(f"\nTraining time: {elapsed:.1f}s | Model size: {size_mb:.2f} MB")
    print(f"Best Val: {best_acc*100:.2f}% | Test: {te_acc*100:.2f}% (loss {te_loss:.4f}) | Robustness: {ro_acc*100:.2f}% (loss {ro_loss:.4f})")


if __name__ == "__main__":
    main()

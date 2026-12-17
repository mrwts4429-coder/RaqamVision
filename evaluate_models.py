"""Local diagnostic for model loading and example sheet inference.

This script reports segmentation and model predictions; it does not infer
ground-truth accuracy unless labels are supplied by the caller.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from segmentation import segment_digits


ARABIC = "٠١٢٣٤٥٦٧٨٩"


def cnn_model():
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        nn.Linear(128, 10),
    )
    model.load_state_dict(torch.load("finetuned_cnn.pth", map_location="cpu"))
    model.eval()
    return model


def resnet_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.load_state_dict(torch.load("finetuned_resnet18.pth", map_location="cpu"))
    model.eval()
    return model


cnn_tf = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

resnet_tf = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


@torch.no_grad()
def predict(model, crops, transform, dot_flags=None):
    predictions = []
    confidences = []
    for i, crop in enumerate(crops):
        tensor = transform(
            Image.fromarray(crop.astype(np.uint8)).convert("L")
        ).unsqueeze(0)
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        if dot_flags is not None and i < len(dot_flags):
            if dot_flags[i]:
                pred = 0
            else:
                masked = probabilities.clone()
                masked[0] = 0
                pred = int(masked.argmax().item())
        else:
            pred = int(probabilities.argmax().item())
        predictions.append(pred)
        confidences.append(float(probabilities[pred].item()) * 100)
    return predictions, confidences


def evaluate(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    _, digits_28, digits_224, dot_flags = segment_digits(image, return_info=True)

    cnn = cnn_model()
    cnn_predictions, cnn_confidence = predict(cnn, digits_28, cnn_tf, dot_flags)

    resnet = resnet_model()
    resnet_predictions, resnet_confidence = predict(resnet, digits_224, resnet_tf, dot_flags)

    print(path)
    print("boxes:", len(digits_28))
    print("CNN:", "".join(map(str, cnn_predictions)))
    print("CNN Arabic:", " ".join(f"U+{ord(ARABIC[index]):04X}" for index in cnn_predictions))
    print("CNN confidence:", [round(value, 1) for value in cnn_confidence])
    print("ResNet:", "".join(map(str, resnet_predictions)))
    print("ResNet Arabic:", " ".join(f"U+{ord(ARABIC[index]):04X}" for index in resnet_predictions))
    print("ResNet confidence:", [round(value, 1) for value in resnet_confidence])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    for image in args.images:
        evaluate(Path(image))

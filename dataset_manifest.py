import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
rows = []


def add_dataset(source, split, class_folder, pattern):
    folder = ROOT / source / class_folder
    if folder.is_dir():
        count = sum(1 for p in folder.glob(pattern) if p.is_file())
        rows.append({
            "source": source,
            "split": split,
            "class": class_folder,
            "file_count": count,
            "status": "available",
        })
    else:
        rows.append({
            "source": source,
            "split": split,
            "class": class_folder,
            "file_count": 0,
            "status": "missing",
        })


for digit in range(10):
    add_dataset("my-images", "not_split", str(digit), "*")

for digit in range(10):
    add_dataset(
        "Task1_Deliverable/01_kaggle_ahcd_upright",
        "extracted source",
        str(digit),
        "*",
    )

for digit in range(10):
    add_dataset(
        "Task1_Deliverable/02_handwritten_cropped",
        "handwritten cropped",
        str(digit),
        "*",
    )

for split_name in ("train", "val", "test"):
    for digit in range(10):
        add_dataset(
            f"Task1_Deliverable/03_final_dataset_splits/{split_name}",
            split_name,
            str(digit),
            "*",
        )

for digit in range(10):
    add_dataset(
        "Task1_Deliverable/04_robustness_test_set",
        "robustness",
        str(digit),
        "*",
    )

output = ROOT / "dataset_manifest.csv"
with output.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=["source", "split", "class", "file_count", "status"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {output}")

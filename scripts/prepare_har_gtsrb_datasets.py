"""Prepare UCI HAR and GTSRB as fixed local NPZ datasets (like Fashion-MNIST and FEMNIST).

    python scripts/prepare_har_gtsrb_datasets.py --dataset uci_har
    python scripts/prepare_har_gtsrb_datasets.py --dataset gtsrb

Download the official archives first (they are read, never executed or extracted to disk):

    data/raw/uci_har_download/har.zip
        https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip
    data/raw/gtsrb_download/GTSRB_Final_Training_Images.zip, GTSRB_Final_Test_Images.zip, GTSRB_Final_Test_GT.zip
        https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/

UCI HAR (Anguita et al., 2013): 6 activities recorded by a waist-worn smartphone, 2.56 s
windows of 128 steps. The 9 raw inertial signals (body acceleration, gyroscope and total
acceleration, x/y/z) of each window form a 128x9 one-channel input. The official
subject-wise split (7,352 train / 2,947 test windows from different people) is kept. Each
signal is scaled to 0..255 with its minimum and maximum over the training windows (test
values are clipped to that range) and stored as uint8, like an image.

GTSRB (Stallkamp et al., 2012): 43 traffic-sign classes. Each image is cropped to its
annotated sign region and resized to 32x32 RGB (bilinear). The official 39,209 / 12,630
train/test split is kept.

Each dataset gets ``models/baseline_architecture.json``: the same plain CNN as Fashion-MNIST
and FEMNIST (two 3x3 conv blocks with batch normalization, global pooling, a 128-unit dense
head) with this dataset's input shape and classes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
GTSRB_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
HAR_CLASSES = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]
HAR_SIGNALS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)
HAR_STEPS = 128
HAR_COUNTS = {"train": 7_352, "test": 2_947}
GTSRB_CLASSES = [f"sign_{index:02d}" for index in range(43)]
GTSRB_COUNTS = {"train": 39_209, "test": 12_630}
GTSRB_SIZE = 32
MAX_ARCHIVE_BYTES = 400 * 1024 * 1024
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_SIGN_PIXELS = 1024 * 1024


def _sha256(path: Path) -> str:
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"{path.name} exceeds the size limit")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    if info.file_size > MAX_MEMBER_BYTES:
        raise ValueError(f"Archive member {info.filename} is too large")
    return archive.read(info)


def _har_archive(path: Path) -> zipfile.ZipFile:
    """The UCI download wraps the dataset zip in another zip; open whichever holds the data."""
    outer = zipfile.ZipFile(path)
    if any(name.endswith("y_train.txt") for name in outer.namelist()):
        return outer
    inner = [info for info in outer.infolist() if info.filename.endswith("UCI HAR Dataset.zip")]
    if len(inner) != 1:
        raise ValueError("UCI HAR archive does not contain the dataset")
    return zipfile.ZipFile(io.BytesIO(_read(outer, inner[0])))


def _har_member(archive: zipfile.ZipFile, suffix: str) -> np.ndarray:
    matches = [info for info in archive.infolist() if info.filename.replace("\\", "/").endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"UCI HAR archive must contain exactly one {suffix}")
    return np.loadtxt(io.StringIO(_read(archive, matches[0]).decode("ascii")), dtype=np.float64, ndmin=2)


def load_har(raw: Path) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, object]]:
    path = raw / "uci_har_download" / "har.zip"
    digests = {path.name: _sha256(path)}
    archive = _har_archive(path)
    signals, labels = {}, {}
    for split, count in HAR_COUNTS.items():
        stack = []
        for name in HAR_SIGNALS:
            values = _har_member(archive, f"{split}/Inertial Signals/{name}_{split}.txt")
            if values.shape != (count, HAR_STEPS):
                raise ValueError(f"UCI HAR {name}_{split} has shape {values.shape}")
            stack.append(values)
        signals[split] = np.stack(stack, axis=-1)  # (windows, 128 steps, 9 signals)
        y = _har_member(archive, f"{split}/y_{split}.txt").reshape(-1)
        if y.shape != (count,) or not np.isin(y, np.arange(1, 7)).all():
            raise ValueError(f"UCI HAR y_{split} is invalid")
        labels[split] = (y - 1).astype(np.int64)
    low = signals["train"].min(axis=(0, 1))
    high = signals["train"].max(axis=(0, 1))
    if np.any(high <= low):
        raise ValueError("UCI HAR has a constant signal")
    def scale(values: np.ndarray) -> np.ndarray:
        return np.rint(np.clip((values - low) / (high - low), 0.0, 1.0) * 255.0).astype(np.uint8)
    arrays = {
        "x_train": scale(signals["train"]), "y_train": labels["train"],
        "x_test": scale(signals["test"]), "y_test": labels["test"],
    }
    clipped = float(np.mean((signals["test"] < low) | (signals["test"] > high)))
    details = {
        "signals": list(HAR_SIGNALS),
        "input_layout": "height = 128 time steps (50 Hz, 2.56 s), width = 9 signals",
        "scaling": "per signal, min-max over the training windows, to uint8 0..255",
        "train_min": [float(v) for v in low],
        "train_max": [float(v) for v in high],
        "test_values_clipped_fraction": clipped,
        "split": "official UCI HAR subject-wise split (21 train / 9 test volunteers)",
    }
    return arrays, digests, details


def _gtsrb_rows(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(_read(archive, info).decode("utf-8-sig")), delimiter=";"))


def _gtsrb_image(archive: zipfile.ZipFile, path: str, row: dict[str, str]) -> np.ndarray:
    with Image.open(io.BytesIO(_read(archive, archive.getinfo(path)))) as image:
        if image.width * image.height > MAX_SIGN_PIXELS:
            raise ValueError(f"GTSRB image {path} is too large")
        if (image.width, image.height) != (int(row["Width"]), int(row["Height"])):
            raise ValueError(f"GTSRB image {path} does not match its annotation")
        box = (int(row["Roi.X1"]), int(row["Roi.Y1"]), int(row["Roi.X2"]) + 1, int(row["Roi.Y2"]) + 1)
        sign = image.convert("RGB").crop(box).resize((GTSRB_SIZE, GTSRB_SIZE), Image.BILINEAR)
        return np.asarray(sign, dtype=np.uint8)


def load_gtsrb(raw: Path) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, object]]:
    folder = raw / "gtsrb_download"
    names = ("GTSRB_Final_Training_Images.zip", "GTSRB_Final_Test_Images.zip", "GTSRB_Final_Test_GT.zip")
    digests = {name: _sha256(folder / name) for name in names}
    x_train, y_train = [], []
    with zipfile.ZipFile(folder / names[0]) as train:
        for info in sorted(train.infolist(), key=lambda item: item.filename):
            if not (info.filename.endswith(".csv") and "/GT-" in info.filename):
                continue
            prefix = info.filename.rsplit("/", 1)[0] + "/"
            for row in _gtsrb_rows(train, info):
                x_train.append(_gtsrb_image(train, prefix + row["Filename"], row))
                y_train.append(int(row["ClassId"]))
    with zipfile.ZipFile(folder / names[2]) as truth_zip:
        truth_info = [info for info in truth_zip.infolist() if info.filename.endswith(".csv")]
        if len(truth_info) != 1:
            raise ValueError("GTSRB test ground-truth archive must contain one CSV")
        truth = {row["Filename"]: row for row in _gtsrb_rows(truth_zip, truth_info[0])}
    x_test, y_test = [], []
    with zipfile.ZipFile(folder / names[1]) as test:
        images = sorted(info.filename for info in test.infolist() if info.filename.endswith(".ppm"))
        for path in images:
            row = truth[path.rsplit("/", 1)[1]]
            x_test.append(_gtsrb_image(test, path, row))
            y_test.append(int(row["ClassId"]))
    arrays = {
        "x_train": np.stack(x_train), "y_train": np.asarray(y_train, dtype=np.int64),
        "x_test": np.stack(x_test), "y_test": np.asarray(y_test, dtype=np.int64),
    }
    for split, count in GTSRB_COUNTS.items():
        if arrays[f"y_{split}"].shape != (count,):
            raise ValueError(f"GTSRB {split} has {arrays[f'y_{split}'].size} images, expected {count}")
    details = {"preprocessing": "crop to the annotated sign region, bilinear resize to 32x32 RGB",
               "split": "official GTSRB final training / test sets"}
    return arrays, digests, details


def baseline_architecture(dataset: str, classes: list[str], input_shape: list[int]) -> dict[str, object]:
    conv = lambda filters: {"activation": "relu", "filters": filters, "kernel_size": 3, "padding": "same", "strides": 1, "type": "conv2d"}
    return {
        "classes": classes,
        "dataset_name": dataset,
        "initialization_seed": 42,
        "input_shape": input_shape,
        "layers": [
            conv(32), {"type": "batch_normalization"}, {"pool_size": 2, "type": "max_pooling2d"},
            conv(64), {"type": "batch_normalization"}, {"pool_size": 2, "type": "max_pooling2d"},
            {"type": "global_average_pooling2d"},
            {"activation": "relu", "type": "dense", "units": 128},
            {"rate": 0.2, "type": "dropout"},
            {"activation": "linear", "type": "dense", "units": len(classes)},
        ],
        "model_type": "custom",
        "num_classes": len(classes),
        "training": {"batch_size": 32, "learning_rate": 0.001, "optimizer": "adam"},
    }


def prepare(dataset: str, dataset_root: Path, raw: Path) -> dict[str, object]:
    target = dataset_root / dataset
    if target.exists():
        raise FileExistsError(f"{target} already exists; refusing to replace existing dataset data")
    if dataset == "uci_har":
        arrays, digests, details = load_har(raw)
        classes, source, url, shape = HAR_CLASSES, "UCI HAR (raw inertial signals)", HAR_URL, [HAR_STEPS, len(HAR_SIGNALS), 1]
    else:
        arrays, digests, details = load_gtsrb(raw)
        classes, source, url, shape = GTSRB_CLASSES, "official GTSRB", GTSRB_URL, [GTSRB_SIZE, GTSRB_SIZE, 3]
    for key in ("y_train", "y_test"):
        if np.bincount(arrays[key], minlength=len(classes)).min() == 0:
            raise ValueError(f"{dataset} {key} is missing a class")
    labels = np.concatenate((arrays["y_train"], arrays["y_test"]))
    counts = Counter(classes[int(label)] for label in labels.tolist())
    n_train, n_test = int(arrays["y_train"].size), int(arrays["y_test"].size)
    size_key, channels = f"{shape[0]}x{shape[1]}", str(shape[2])
    dataset_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dataset}-", dir=dataset_root) as temporary:
        staging = Path(temporary) / dataset
        (staging / "models").mkdir(parents=True)
        np.savez_compressed(staging / f"{dataset}.npz", **arrays)
        metadata = {
            "dataset_name": dataset,
            "classes": classes,
            "class_counts": {name: int(counts.get(name, 0)) for name in classes},
            "image_sizes": {name: {size_key: int(counts.get(name, 0))} for name in classes},
            "image_channels": {name: {channels: int(counts.get(name, 0))} for name in classes},
            "image_count": n_train + n_test,
            "expanded_image_bytes": (n_train + n_test) * shape[0] * shape[1] * shape[2],
            "source": source,
            "source_url": url,
            "source_sha256": digests,
            "source_split_policy": {"type": f"official_{dataset}_npz"},
            "source_split_counts": {"train": n_train, "test": n_test},
            "source_details": details,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (staging / "models" / "baseline_architecture.json").write_text(
            json.dumps(baseline_architecture(dataset, classes, shape), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(staging, target)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("uci_har", "gtsrb"), required=True)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "datasets")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    metadata = prepare(args.dataset, args.dataset_root.resolve(), args.raw_root.resolve())
    print(json.dumps({k: metadata[k] for k in ("dataset_name", "image_count", "source_split_counts", "source")}, indent=2))


if __name__ == "__main__":
    main()

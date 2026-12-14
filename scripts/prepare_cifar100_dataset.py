"""Register official CIFAR-100 (100 fine classes) as a fixed NPZ dataset, like CIFAR-10.

    python scripts/prepare_cifar100_dataset.py --archive data/raw/cifar100_download/cifar-100-python.tar.gz

The official 50,000 / 10,000 train/test split and the 100 fine labels are kept. The
archive's MD5 must match the official one. Its batches are Python pickles, so they are
read with an unpickler that only rebuilds plain containers and numpy arrays.

``models/baseline_architecture.json`` is the CIFAR-10 baseline (the same 6-conv CNN,
batch size 8, Adam 1e-3, seed 42) with a 100-unit output layer, so CIFAR-10 and
CIFAR-100 runs start from the same design.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import tarfile
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET_NAME = "cifar100"
CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR100_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
SPLIT_POLICY = {"type": "official_cifar100_npz"}
ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):  # noqa: ANN201
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"CIFAR-100 pickle refers to {module}.{name}")
        return super().find_class(module, name)


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _member(archive: tarfile.TarFile, name: str) -> dict:
    info = archive.getmember(f"cifar-100-python/{name}")
    if not info.isfile():
        raise ValueError(f"CIFAR-100 member {name} is not a file")
    data = archive.extractfile(info).read()
    payload = _ArrayUnpickler(io.BytesIO(data), encoding="bytes").load()
    if not isinstance(payload, dict):
        raise ValueError(f"CIFAR-100 member {name} is not a dictionary")
    return payload


def _split(payload: dict, count: int) -> tuple[np.ndarray, np.ndarray]:
    images = np.asarray(payload[b"data"], dtype=np.uint8)
    labels = np.asarray(payload[b"fine_labels"], dtype=np.int64)
    if images.shape != (count, 3072) or labels.shape != (count,):
        raise ValueError("CIFAR-100 batch has an unexpected shape")
    return images.reshape(count, 3, 32, 32).transpose(0, 2, 3, 1).copy(), labels


def load_cifar100(archive_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    with tarfile.open(archive_path, mode="r:gz") as archive:
        meta = _member(archive, "meta")
        x_train, y_train = _split(_member(archive, "train"), 50_000)
        x_test, y_test = _split(_member(archive, "test"), 10_000)
    classes = [name.decode("ascii") for name in meta[b"fine_label_names"]]
    if len(classes) != 100 or len(set(classes)) != 100:
        raise ValueError("CIFAR-100 must have 100 distinct fine classes")
    return {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}, classes


def baseline_architecture(classes: list[str]) -> dict[str, object]:
    """The CIFAR-10 baseline design with a 100-class output layer."""
    cifar10 = json.loads((ROOT / "data" / "datasets" / "cifar10" / "models" / "baseline_architecture.json")
                         .read_text(encoding="utf-8"))
    layers = json.loads(json.dumps(cifar10["layers"]))
    if layers[-1].get("type") != "dense" or layers[-1].get("units") != 10:
        raise ValueError("The CIFAR-10 baseline must end in a 10-unit dense layer")
    head_in = next(layer["units"] for layer in reversed(layers[:-1]) if layer.get("type") == "dense")
    layers[-1]["units"] = len(classes)
    parameters = cifar10["parameter_count"] - (head_in * 10 + 10) + head_in * len(classes) + len(classes)
    return {
        "classes": classes,
        "dataset_name": DATASET_NAME,
        "initialization_seed": cifar10["initialization_seed"],
        "input_shape": [32, 32, 3],
        "layers": layers,
        "model_type": "custom",
        "num_classes": len(classes),
        "parameter_count": parameters,
        "training": dict(cifar10["training"]),
    }


def prepare(archive_path: Path, dataset_root: Path) -> dict[str, object]:
    target = dataset_root / DATASET_NAME
    if target.exists():
        raise FileExistsError(f"{target} already exists; refusing to replace existing dataset data")
    if archive_path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("CIFAR-100 archive exceeds the size limit")
    archive_md5 = _md5(archive_path)
    if archive_md5 != CIFAR100_MD5:
        raise ValueError("CIFAR-100 archive checksum does not match the official archive")
    arrays, classes = load_cifar100(archive_path)
    for key in ("y_train", "y_test"):
        if np.bincount(arrays[key], minlength=100).min() == 0:
            raise ValueError(f"CIFAR-100 {key} is missing a class")
    labels = np.concatenate((arrays["y_train"], arrays["y_test"]))
    counts = Counter(classes[int(label)] for label in labels.tolist())
    with tempfile.TemporaryDirectory(prefix=".cifar100-", dir=dataset_root) as temporary:
        staging = Path(temporary) / DATASET_NAME
        (staging / "models").mkdir(parents=True)
        np.savez_compressed(staging / "cifar100.npz", **arrays)
        metadata = {
            "dataset_name": DATASET_NAME,
            "classes": classes,
            "class_counts": {name: int(counts[name]) for name in classes},
            "image_sizes": {name: {"32x32": int(counts[name])} for name in classes},
            "image_channels": {name: {"3": int(counts[name])} for name in classes},
            "image_count": int(labels.size),
            "expanded_image_bytes": int(labels.size) * 32 * 32 * 3,
            "source": "official CIFAR-100 (fine labels)",
            "source_url": CIFAR100_URL,
            "source_archive_md5": archive_md5,
            "source_split_policy": SPLIT_POLICY,
            "source_split_counts": {"train": 50_000, "test": 10_000},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
        (staging / "models" / "baseline_architecture.json").write_text(
            json.dumps(baseline_architecture(classes), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(staging, target)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "raw" / "cifar100_download" / "cifar-100-python.tar.gz")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "datasets")
    args = parser.parse_args()
    metadata = prepare(args.archive.resolve(), args.dataset_root.resolve())
    print(json.dumps({k: metadata[k] for k in ("dataset_name", "image_count", "source_split_counts",
                                               "source_archive_md5")}, indent=2))


if __name__ == "__main__":
    main()

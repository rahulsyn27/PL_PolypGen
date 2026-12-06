"""
Dataset registry.

Every dataset is loaded as a list of per-source datasets plus its class names:
- "sites" datasets (PolypGen, Fed-ISIC2019) return one dataset per real hospital. Each hospital
  becomes one client, so H2 (feature shift) is real and on by default.
- "pooled" datasets (HyperKvasir, BloodMNIST) return a single dataset. main.py splits it into
  --num_clients piles (IID, or Dirichlet when H1 is on), so H2 is always off.

To add a dataset: write a loader that returns (list_of_datasets, class_names), and register it in
DATASETS with its kind and default path. Prepared datasets use the NpyDataset layout written by
prepare_data.py.
"""
import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.polypgen import PolypGenDataset


class NpyDataset(Dataset):
    """
    Images prepared by prepare_data.py:
      images.npy  uint8 (N, H, W, 3), opened memory-mapped
      labels.npy  int64 (N,)
      groups.npy  int64 (N,) hospital id per image (sites datasets only)
      classes.json list of class names
    Returns (float tensor CHW in [0, 1], label), like PolypGenDataset.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images
        self.targets = torch.as_tensor(np.asarray(labels, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        image = torch.from_numpy(np.ascontiguousarray(self.images[idx]).transpose(2, 0, 1)).float().div_(255.0)
        return image, self.targets[idx]


def _read_prepared(data_dir: str):
    images_path = os.path.join(data_dir, "images.npy")
    if not os.path.exists(images_path):
        raise FileNotFoundError(
            f"No prepared data at {data_dir} (missing images.npy).\n"
            f"Run prepare_data.py for this dataset first, see DATASETS.md."
        )
    images = np.load(images_path, mmap_mode="r")
    labels = np.load(os.path.join(data_dir, "labels.npy")).astype(np.int64)
    groups_path = os.path.join(data_dir, "groups.npy")
    groups = np.load(groups_path).astype(np.int64) if os.path.exists(groups_path) else None
    with open(os.path.join(data_dir, "classes.json")) as f:
        classes = json.load(f)
    return images, labels, groups, classes


def load_polypgen(data_dir: str, **_) -> Tuple[List[Dataset], List[str]]:
    """PolypGen single frames: client i holds center C{i+1}. Label 1 = mask contains a polyp."""
    return [PolypGenDataset(root_dir=data_dir, center_id=cid) for cid in range(1, 7)], ["no_polyp", "polyp"]


def load_fed_isic2019(data_dir: str, **_) -> Tuple[List[Dataset], List[str]]:
    """Fed-ISIC2019: 6 clients from FLamby's center assignment, 8 classes."""
    images, labels, groups, classes = _read_prepared(data_dir)
    if groups is None:
        raise FileNotFoundError(f"{data_dir}/groups.npy is missing; Fed-ISIC2019 needs the hospital of each image.")
    sites = []
    for center in sorted(np.unique(groups)):
        idx = np.where(groups == center)[0]
        sites.append(NpyDataset(_Rows(images, idx), labels[idx]))
    return sites, classes


def load_hyperkvasir(data_dir: str, min_class_images: int = 100, **_) -> Tuple[List[Dataset], List[str]]:
    """
    HyperKvasir labelled images, pooled. Classes with fewer than min_class_images images are dropped
    (several have under 50 images, which Dirichlet H1 would leave with almost no test images).
    """
    images, labels, _, classes = _read_prepared(data_dir)
    counts = np.bincount(labels, minlength=len(classes))
    kept = [c for c in range(len(classes)) if counts[c] >= min_class_images]
    if len(kept) < 2:
        raise ValueError(f"Only {len(kept)} HyperKvasir classes have >= {min_class_images} images.")
    remap = {old: new for new, old in enumerate(kept)}
    idx = np.where(np.isin(labels, kept))[0]
    new_labels = np.array([remap[int(l)] for l in labels[idx]], dtype=np.int64)
    dropped = [f"{classes[c]} ({counts[c]})" for c in range(len(classes)) if c not in remap]
    if dropped:
        print(f"[HyperKvasir] kept {len(kept)} classes with >= {min_class_images} images; dropped: {', '.join(dropped)}")
    return [NpyDataset(_Rows(images, idx), new_labels)], [classes[c] for c in kept]


def load_bloodmnist(data_dir: str, **_) -> Tuple[List[Dataset], List[str]]:
    """BloodMNIST, pooled (the official train/val/test splits are merged and re-split per client)."""
    images, labels, _, classes = _read_prepared(data_dir)
    return [NpyDataset(images, labels)], classes


class _Rows:
    """Row view of a (memory-mapped) array, without copying it."""

    def __init__(self, array: np.ndarray, rows: np.ndarray):
        self.array = array
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.array[self.rows[i]]


@dataclass
class DatasetSpec:
    loader: Callable[..., Tuple[List[Dataset], List[str]]]
    kind: str  # "sites" or "pooled"
    default_dir: str


DATASETS: Dict[str, DatasetSpec] = {
    "polypgen": DatasetSpec(load_polypgen, "sites", "data/PolypGen"),
    "fed_isic2019": DatasetSpec(load_fed_isic2019, "sites", "data/fed_isic2019"),
    "hyperkvasir": DatasetSpec(load_hyperkvasir, "pooled", "data/hyperkvasir"),
    "bloodmnist": DatasetSpec(load_bloodmnist, "pooled", "data/bloodmnist"),
}

DEFAULT_DATA_DIRS: Dict[str, str] = {name: spec.default_dir for name, spec in DATASETS.items()}


def dataset_kind(name: str) -> str:
    return DATASETS[name].kind


def load_center_datasets(name: str, data_dir: str, min_class_images: int = 100) -> Tuple[List[Dataset], List[str]]:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Registered: {sorted(DATASETS)}")
    return DATASETS[name].loader(data_dir, min_class_images=min_class_images)


def get_labels(dataset: Dataset) -> np.ndarray:
    """Label of every sample, read from .targets when available, else by indexing the dataset."""
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        return np.asarray(targets.numpy() if hasattr(targets, "numpy") else targets, dtype=np.int64)
    return np.array([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)

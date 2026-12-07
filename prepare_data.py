#!/usr/bin/env python3
"""
Convert the downloaded datasets into the fast layout main.py reads (see DATASETS.md for downloads):

  data/<dataset>/images.npy    uint8 (N, H, W, 3), resized once
  data/<dataset>/labels.npy    int64 (N,)
  data/<dataset>/groups.npy    int64 (N,) hospital id (Fed-ISIC2019 only)
  data/<dataset>/classes.json  class names

Decoding full-size JPEGs in every one of the 408 runs would dominate run time; this does it once.

Examples:
  python prepare_data.py fed_isic2019 --from_hf        # easiest: Hugging Face flwrlabs/fed-isic2019 (144 MB)
  python prepare_data.py fed_isic2019 --raw_dir /data/raw/isic2019 --split_csv /data/raw/isic2019/train_test_split
  python prepare_data.py hyperkvasir  --raw_dir /data/raw/hyper-kvasir/labeled-images
  python prepare_data.py bloodmnist   --raw_dir /data/raw/bloodmnist        # or --download
"""
import argparse
import csv
import json
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ISIC_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
BLOODMNIST_CLASSES = ["basophil", "eosinophil", "erythroblast", "immature_granulocytes",
                      "lymphocyte", "monocyte", "neutrophil", "platelet"]
BLOODMNIST_URL = "https://zenodo.org/records/10519652/files/bloodmnist_{size}.npz?download=1"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def resize_crop(img: Image.Image, size: int) -> np.ndarray:
    """Resize the shorter side to `size`, then centre-crop to size x size (keeps the aspect ratio)."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def load_resized(path_and_size):
    path, size = path_and_size
    return resize_crop(Image.open(path), size)


def write_images(paths, size, out_dir: Path, workers: int):
    """Resize all images in parallel straight into a memory-mapped images.npy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(out_dir / "images.npy", mode="w+", dtype=np.uint8, shape=(len(paths), size, size, 3))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, arr in enumerate(pool.map(load_resized, [(p, size) for p in paths], chunksize=64)):
            images[i] = arr
            if (i + 1) % 2000 == 0 or i + 1 == len(paths):
                print(f"  {i + 1}/{len(paths)} images", flush=True)
    images.flush()


def save_meta(out_dir: Path, labels, classes, groups=None):
    np.save(out_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
    if groups is not None:
        np.save(out_dir / "groups.npy", np.asarray(groups, dtype=np.int64))
    with open(out_dir / "classes.json", "w") as f:
        json.dump(classes, f)
    counts = np.bincount(np.asarray(labels), minlength=len(classes))
    print("Class counts: " + ", ".join(f"{c}={n}" for c, n in zip(classes, counts)))
    if groups is not None:
        print("Images per hospital: " + str(np.bincount(np.asarray(groups)).tolist()))
    print(f"Done: {out_dir}")


def find_image(raw_dir: Path, stem: str):
    for sub in ["ISIC_2019_Training_Input_preprocessed", "ISIC_2019_Training_Input", "."]:
        for ext in IMAGE_EXTS:
            p = raw_dir / sub / f"{stem}{ext}"
            if p.exists():
                return p
    return None


HF_ISIC = "flwrlabs/fed-isic2019"


def isic_from_rows(rows, size: int, out_dir: Path, classes=None):
    """rows: sized iterable of dicts with 'image' (PIL), 'label' (0-7), 'center' (0-5)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(out_dir / "images.npy", mode="w+", dtype=np.uint8, shape=(len(rows), size, size, 3))
    labels, groups = [], []
    for i, row in enumerate(rows):
        images[i] = resize_crop(row["image"], size)
        labels.append(int(row["label"]))
        groups.append(int(row["center"]))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(rows)} images", flush=True)
    images.flush()
    save_meta(out_dir, labels, list(classes or ISIC_CLASSES), groups)


def prepare_isic_hf(args):
    """
    Fed-ISIC2019 from Hugging Face (Flower's copy of FLamby's version: same 23,247 images, same 6
    centers, images already shrunk, about 144 MB). Its train and test splits are merged; main.py
    makes its own stratified split inside each hospital, as for every dataset.
    Needs: pip install datasets
    """
    try:
        from datasets import concatenate_datasets, load_dataset
    except ImportError:
        sys.exit("pip install datasets   (needed for --from_hf)")
    ds = load_dataset(HF_ISIC, cache_dir=args.raw_dir)
    full = concatenate_datasets([ds[s] for s in ds.keys()])
    # The Hub copy names its labels "0".."7"; they are FLamby's targets, in ISIC_CLASSES order.
    names = getattr(full.features.get("label"), "names", None)
    if names and len(names) != len(ISIC_CLASSES):
        sys.exit(f"Expected 8 classes in {HF_ISIC}, found {len(names)}: {names}")
    print(f"Fed-ISIC2019 (Hugging Face): {len(full)} images; labels 0-7 = {ISIC_CLASSES}")
    isic_from_rows(full, args.size, Path(args.out_dir or "data/fed_isic2019"))


def prepare_isic(args):
    """
    Fed-ISIC2019: image list, label (target 0-7) and hospital (center 0-5) come from FLamby's
    train_test_split CSV (columns image, ..., target, center, fold). FLamby's train/test fold is
    ignored: main.py makes its own stratified split inside each client, like for the other datasets.
    """
    raw_dir = Path(args.raw_dir)
    split_csv = Path(args.split_csv) if args.split_csv else raw_dir / "train_test_split"
    if not split_csv.exists():
        sys.exit(f"Missing {split_csv}. Download FLamby's train_test_split file, see DATASETS.md.")
    paths, labels, groups, missing = [], [], [], []
    with open(split_csv) as f:
        for row in csv.DictReader(f):
            p = find_image(raw_dir, row["image"])
            if p is None:
                missing.append(row["image"])
                continue
            paths.append(str(p))
            labels.append(int(float(row["target"])))
            groups.append(int(float(row["center"])))
    if missing:
        sys.exit(f"{len(missing)} images listed in {split_csv} were not found under {raw_dir} (first: {missing[:3]}).")
    print(f"Fed-ISIC2019: {len(paths)} images")
    out_dir = Path(args.out_dir or "data/fed_isic2019")
    write_images(paths, args.size, out_dir, args.workers)
    save_meta(out_dir, labels, ISIC_CLASSES, groups)


def prepare_hyperkvasir(args):
    """
    HyperKvasir labelled images: <tract>/<category>/<class>/*.jpg. The class is the folder name.
    All 23 classes are kept here; main.py drops small ones with --min_class_images (default 100).
    """
    raw_dir = Path(args.raw_dir)
    files = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        sys.exit(f"No images under {raw_dir}. Point --raw_dir at the unzipped labeled-images folder.")
    classes = sorted({p.parent.name for p in files})
    index = {c: i for i, c in enumerate(classes)}
    labels = [index[p.parent.name] for p in files]
    print(f"HyperKvasir: {len(files)} images in {len(classes)} classes")
    out_dir = Path(args.out_dir or "data/hyperkvasir")
    write_images([str(p) for p in files], args.size, out_dir, args.workers)
    save_meta(out_dir, labels, classes)


def prepare_bloodmnist(args):
    """BloodMNIST (MedMNIST v2/v3): train, val and test are merged into one pooled set."""
    raw_dir = Path(args.raw_dir or "data/raw/bloodmnist")
    size = args.size if args.size in (28, 64, 128, 224) else 64
    npz_name = "bloodmnist.npz" if size == 28 else f"bloodmnist_{size}.npz"
    npz_path = raw_dir / npz_name
    if not npz_path.exists():
        if not args.download:
            sys.exit(f"Missing {npz_path}. Download it (see DATASETS.md) or add --download.")
        raw_dir.mkdir(parents=True, exist_ok=True)
        url = BLOODMNIST_URL.format(size=size) if size != 28 else BLOODMNIST_URL.replace("_{size}", "")
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, npz_path)
    data = np.load(npz_path)
    images = np.concatenate([data[f"{s}_images"] for s in ["train", "val", "test"]]).astype(np.uint8)
    labels = np.concatenate([data[f"{s}_labels"] for s in ["train", "val", "test"]]).reshape(-1).astype(np.int64)
    if images.ndim == 3:
        images = np.repeat(images[..., None], 3, axis=-1)
    out_dir = Path(args.out_dir or "data/bloodmnist")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "images.npy", images)
    print(f"BloodMNIST: {len(labels)} images at {size}x{size}")
    save_meta(out_dir, labels, BLOODMNIST_CLASSES)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["fed_isic2019", "hyperkvasir", "bloodmnist"])
    parser.add_argument("--raw_dir", type=str, default=None, help="Folder with the downloaded files")
    parser.add_argument("--split_csv", type=str, default=None, help="Fed-ISIC2019: FLamby's train_test_split file")
    parser.add_argument("--out_dir", type=str, default=None, help="Default: data/<dataset>")
    parser.add_argument("--size", type=int, default=None, help="Image size (default 224; BloodMNIST 64)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--download", action="store_true", help="BloodMNIST: download the npz if missing")
    parser.add_argument("--from_hf", action="store_true", help=f"Fed-ISIC2019: load from Hugging Face ({HF_ISIC})")
    args = parser.parse_args()
    if args.size is None:
        args.size = 64 if args.dataset == "bloodmnist" else 224
    if args.dataset == "fed_isic2019" and args.from_hf:
        prepare_isic_hf(args)
        return
    if args.dataset != "bloodmnist" and not args.raw_dir:
        parser.error("--raw_dir is required")
    {"fed_isic2019": prepare_isic, "hyperkvasir": prepare_hyperkvasir, "bloodmnist": prepare_bloodmnist}[args.dataset](args)


if __name__ == "__main__":
    main()

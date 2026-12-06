#!/usr/bin/env python3
"""
Tiny random datasets in the same layout as the real ones, for a quick end-to-end check of the code
(no real data needed):  python tests/make_fake_data.py --root /tmp/fake_data
Then: python main.py --dataset bloodmnist --data_dir /tmp/fake_data/bloodmnist --global_epoch 1 --local_epoch 1 --model simplecnn
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def prepared(root: Path, name, n, classes, size, groups=None, seed=0):
    rng = np.random.RandomState(seed)
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    labels = rng.randint(0, len(classes), size=n)
    images = rng.randint(0, 255, size=(n, size, size, 3), dtype=np.uint8)
    # Make the label visible in the image so training can learn something
    images[:, :4, :4, :] = (labels[:, None, None, None] * 30).astype(np.uint8)
    np.save(out / "images.npy", images)
    np.save(out / "labels.npy", labels.astype(np.int64))
    if groups is not None:
        np.save(out / "groups.npy", rng.randint(0, groups, size=n).astype(np.int64))
    (out / "classes.json").write_text(json.dumps(classes))


def polypgen(root: Path, per_center=30, seed=0):
    rng = np.random.RandomState(seed)
    for c in range(1, 7):
        img_dir = root / "PolypGen" / f"data_C{c}" / f"images_C{c}"
        mask_dir = root / "PolypGen" / f"data_C{c}" / f"masks_C{c}"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_center):
            Image.fromarray(rng.randint(0, 255, (40, 50, 3), dtype=np.uint8)).save(img_dir / f"C{c}_{i}.jpg")
            mask = np.zeros((40, 50), dtype=np.uint8)
            if rng.rand() < 0.7:
                mask[10:20, 10:20] = 255
            Image.fromarray(mask).save(mask_dir / f"C{c}_{i}_mask.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/fake_data")
    a = ap.parse_args()
    root = Path(a.root)
    prepared(root, "fed_isic2019", 600, ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"], 32, groups=6)
    prepared(root, "hyperkvasir", 900, [f"class_{i}" for i in range(10)], 32)
    prepared(root, "bloodmnist", 900, [f"cell_{i}" for i in range(8)], 32)
    polypgen(root)
    print(f"Fake datasets written to {root}")

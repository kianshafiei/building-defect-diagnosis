"""Versioned subset preparation; no dataset files are included in the repository."""

import argparse
import hashlib
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from defects import CLASSES

REVISION = "7aa4a3e6fd8818d94bdf51b9d02ea0443808f68b"
BASE = f"https://huggingface.co/datasets/Voxel51/dacl10k/resolve/{REVISION}/"
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def labels(sample):
    return {p["label"] for p in sample["semseg_ground_truth_filled"]["polylines"]}


def choose(pool, count, seed):
    """Seeded class-coverage sampling, then random fill; intentionally not representative."""
    pool = sorted(pool, key=lambda x: x["name"])
    random.Random(seed).shuffle(pool)
    selected = {}
    quota = max(1, count // 12)
    for label in CLASSES:
        candidates = [s for s in pool if label in labels(s)]
        if len(candidates) < quota:
            raise ValueError(f"Insufficient samples for {label}: {len(candidates)}")
        for sample in candidates[:quota]:
            selected[sample["name"]] = sample
    for sample in pool:
        if len(selected) >= count:
            break
        selected[sample["name"]] = sample
    if len(selected) != count:
        raise ValueError("Requested split size cannot be satisfied")
    return sorted(selected.values(), key=lambda x: x["name"])


def split_samples(samples, seed=42, train_count=360, val_count=72, test_count=72):
    annotated = [s for s in samples if s.get("semseg_ground_truth_filled")]
    train_pool = [s for s in annotated if s["tags"] == ["train"]]
    validation = choose(train_pool, val_count, seed + 1)
    val_names = {s["name"] for s in validation}
    training = choose([s for s in train_pool if s["name"] not in val_names], train_count, seed)
    testing = choose([s for s in annotated if s["tags"] == ["validation"]], test_count, seed + 2)
    return {"train": training, "val": validation, "test": testing}


def rasterize(sample, size):
    """Independent binary channels preserve overlapping annotations."""
    masks = []
    for label in CLASSES:
        mask = Image.new("L", (size, size))
        draw = ImageDraw.Draw(mask)
        for poly in sample["semseg_ground_truth_filled"]["polylines"]:
            if poly["label"] == label:
                for points in poly["points"]:
                    if len(points) >= 3:
                        draw.polygon([(x * size, y * size) for x, y in points], fill=1)
        masks.append(np.asarray(mask, dtype=np.uint8))
    return np.stack(masks)


def download(url, path):
    path = Path(path)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, partial)
            partial.replace(path)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def prepare(root, seed=42, size=384, train_count=360, val_count=72, test_count=72):
    started = time.perf_counter()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    download(BASE + "samples.json", root / "samples.json")
    samples = json.loads((root / "samples.json").read_text(encoding="utf-8"))["samples"]
    splits = split_samples(samples, seed, train_count, val_count, test_count)

    def fetch(sample):
        path = root / "images" / (sample["name"] + ".jpg")
        download(BASE + sample["filepath"], path)
        with Image.open(path) as image:
            if image.size != (sample["metadata"]["width"], sample["metadata"]["height"]):
                raise ValueError(f"Unexpected image size: {path}")
            rgb = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
        mask = rasterize(sample, size)
        cache = root / "prepared" / (sample["name"] + ".npz")
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, image=rgb, mask=mask)
        return {
            "name": sample["name"],
            "source_path": sample["filepath"],
            "source_split": sample["tags"][0],
            "image_sha256": sha256(path),
            "classes": sorted(labels(sample) & set(CLASSES)),
            "positive_pixels": mask.sum(axis=(1, 2)).tolist(),
        }

    manifest = {
        "seed": seed,
        "image_size": size,
        "revision": REVISION,
        "annotation_sha256": sha256(root / "samples.json"),
        "classes": list(CLASSES),
        "splits": {},
    }
    for split, rows in splits.items():
        with ThreadPoolExecutor(max_workers=4) as pool:
            manifest["splits"][split] = list(pool.map(fetch, rows))
        print(f"Prepared {split}: {len(rows)}", flush=True)
    seen = set()
    for rows in manifest["splits"].values():
        hashes = {row["image_sha256"] for row in rows}
        if seen & hashes:
            raise ValueError("Exact duplicate images cross split boundaries")
        seen |= hashes
    manifest["preparation_seconds"] = time.perf_counter() - started
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Preparation: {manifest['preparation_seconds']:.2f}s", flush=True)
    return manifest


class DefectDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.rows = self.manifest["splits"][split]
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with np.load(self.root / "prepared" / (self.rows[index]["name"] + ".npz")) as item:
            image = torch.from_numpy(item["image"].copy()).permute(2, 0, 1).float() / 255
            mask = torch.from_numpy(item["mask"].copy()).float()
        if self.augment and torch.rand(()) < 0.5:
            image, mask = image.flip(-1), mask.flip(-1)
        return (image - MEAN) / STD, mask, self.rows[index]["name"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args()
    prepare(args.root, args.seed, args.size)

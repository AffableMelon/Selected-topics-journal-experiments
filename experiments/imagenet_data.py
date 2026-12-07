"""Index ILSVRC-2012 (ImageNet-1k) without importing torch.

Two layouts are accepted:

* ImageFolder: ``<root>/train/<wnid>/*.JPEG`` and ``<root>/val/<wnid>/*.JPEG``.
* Kaggle "imagenet-object-localization-challenge": ``<root>/ILSVRC/Data/CLS-LOC/train/<wnid>/``
  and a flat ``val/`` folder whose labels come from ``LOC_val_solution.csv``.

Class indices follow the sorted WordNet IDs. This is the order used by the torchvision
and timm ImageNet-1k checkpoints, so all 1,000 logits are scored without remapping.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


IMAGE_SUFFIXES = (".jpeg", ".jpg", ".png")
NUM_CLASSES = 1000
VALIDATION_IMAGES = 50_000
SOLUTION = "LOC_val_solution.csv"


def _files(directory):
    with os.scandir(directory) as entries:
        return sorted(entry.name for entry in entries
                      if entry.is_file() and entry.name.lower().endswith(IMAGE_SUFFIXES))


def _directories(directory):
    with os.scandir(directory) as entries:
        return sorted(entry.name for entry in entries if entry.is_dir())


def locate(root):
    """Return the folder that holds ``train/`` and ``val/``."""
    root = Path(root)
    for base in (root, root / "ILSVRC" / "Data" / "CLS-LOC"):
        if (base / "train").is_dir() and (base / "val").is_dir():
            return base
    raise FileNotFoundError(
        f"No ImageNet-1k train/ and val/ folders under {root}. On Kaggle, add the "
        "'ImageNet Object Localization Challenge' competition data to the notebook."
    )


def _solution_file(root, base):
    for directory in (Path(root), base, *base.parents[:3]):
        candidate = directory / SOLUTION
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"The flat val/ folder needs {SOLUTION} next to the dataset")


class ImageNetIndex:
    """Relative image paths and labels for the official train and validation splits."""

    def __init__(self, root, num_classes=NUM_CLASSES, validation_images=VALIDATION_IMAGES):
        self.root = Path(root)
        self.base = locate(self.root)
        self.wnids = _directories(self.base / "train")
        if len(self.wnids) != num_classes:
            raise ValueError(f"Expected {num_classes} class folders, found {len(self.wnids)}")
        label = {wnid: index for index, wnid in enumerate(self.wnids)}
        self.train = [(f"train/{wnid}/{name}", label[wnid])
                      for wnid in self.wnids for name in _files(self.base / "train" / wnid)]
        folders = _directories(self.base / "val")
        if folders:
            if folders != self.wnids:
                raise ValueError("Validation class folders differ from the training classes")
            self.layout = "imagefolder"
            self.solution = None
            self.validation = [(f"val/{wnid}/{name}", label[wnid])
                               for wnid in folders for name in _files(self.base / "val" / wnid)]
        else:
            self.layout = "kaggle-loc"
            self.solution = _solution_file(self.root, self.base)
            names = {Path(name).stem: name for name in _files(self.base / "val")}
            truth = {}
            with self.solution.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    truth[row["ImageId"]] = row["PredictionString"].split()[0]
            missing = sorted(names.keys() - truth.keys())
            if missing:
                raise ValueError(f"{len(missing)} validation images have no label, e.g. {missing[0]}")
            unknown = {truth[stem] for stem in names} - label.keys()
            if unknown:
                raise ValueError(f"Validation labels outside the training classes: {sorted(unknown)[:3]}")
            self.validation = [(f"val/{names[stem]}", label[truth[stem]]) for stem in sorted(names)]
        if len(self.validation) != validation_images:
            raise ValueError(f"Expected {validation_images:,} validation images, "
                             f"found {len(self.validation):,}")
        if len({target for _, target in self.validation}) != num_classes:
            raise ValueError("Every class must appear in the validation split")

    @classmethod
    def cached(cls, root, num_classes=NUM_CLASSES, validation_images=VALIDATION_IMAGES, cache=None):
        """Reuse a saved file list for the same root; listing 1.28M files can take minutes."""
        key = str(Path(root).resolve())
        if cache:
            try:
                data = json.loads(Path(cache).read_text())
            except (OSError, ValueError):
                data = None
            if (isinstance(data, dict) and data.get("root") == key and data.get("version") == 1
                    and len(data["wnids"]) == num_classes and len(data["validation"]) == validation_images):
                index = cls.__new__(cls)
                index.root, index.base = Path(root), Path(data["base"])
                index.wnids, index.layout = data["wnids"], data["layout"]
                index.solution = Path(data["solution"]) if data["solution"] else None
                index.train = [tuple(row) for row in data["train"]]
                index.validation = [tuple(row) for row in data["validation"]]
                return index
        index = cls(root, num_classes, validation_images)
        if cache:
            cache = Path(cache)
            cache.parent.mkdir(parents=True, exist_ok=True)
            staged = cache.with_name(cache.name + ".tmp")
            staged.write_text(json.dumps({
                "version": 1, "root": key, "base": str(index.base), "wnids": index.wnids,
                "layout": index.layout, "solution": str(index.solution) if index.solution else None,
                "train": index.train, "validation": index.validation,
            }))
            os.replace(staged, cache)
        return index

    @property
    def train_targets(self):
        return np.fromiter((target for _, target in self.train), dtype=np.int64, count=len(self.train))

    def digest(self, samples):
        """Hash relative paths and labels. File contents are hashed only for the proxies."""
        digest = hashlib.sha256()
        for relative, target in samples:
            digest.update(f"{relative}\0{target}\0".encode())
        return digest.hexdigest()

    def content_digest(self, relatives):
        digest = hashlib.sha256()
        for relative in relatives:
            digest.update(f"{relative}\0".encode())
            with open(self.base / relative, "rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        return digest.hexdigest()


def per_class_subset(targets, per_class, rng, exclude=()):
    """Draw ``per_class`` indices from every class, or all indices when it is None."""
    targets = np.asarray(targets)
    available = np.ones(len(targets), dtype=bool)
    available[np.asarray(list(exclude), dtype=np.int64)] = False
    if per_class is None:
        return np.flatnonzero(available)
    order = np.argsort(targets, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(targets[order])) + 1)
    chosen = []
    for group in groups:
        pool = group[available[group]]
        if len(pool) < per_class:
            raise ValueError(f"Class {targets[group[0]]} has {len(pool)} free images, "
                             f"fewer than {per_class}")
        chosen.append(rng.choice(pool, size=per_class, replace=False))
    return np.sort(np.concatenate(chosen))

"""Download verified official CIFAR-10 and persist auditable splits."""
from __future__ import annotations

import argparse
import json

import numpy as np
from torchvision.datasets import CIFAR10

from .common import CLASSES, ROOT, environment, sha256, write_csv, write_json


def prepare():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    train = CIFAR10(str(data / "raw"), train=True, download=True)
    test = CIFAR10(str(data / "raw"), train=False, download=True)
    target = data / "cifar10.npz"
    if not target.exists():
        np.savez(target, train_images=train.data, train_labels=np.array(train.targets),
                 test_images=test.data, test_labels=np.array(test.targets))
    rng = np.random.default_rng(20261201)
    split = {"train": [], "validation": [], "calibration": []}
    labels = np.array(train.targets)
    for c in range(10):
        ix = rng.permutation(np.flatnonzero(labels == c))
        split["train"].extend(ix[:4500])
        split["validation"].extend(ix[4500:4800])
        split["calibration"].extend(ix[4800:])
    split = {k: np.array(sorted(v), dtype=np.int64) for k, v in split.items()}
    assert sum(map(len, split.values())) == 50000
    assert len(set(np.concatenate(list(split.values())).tolist())) == 50000
    split_path = data / "splits.npz"
    if split_path.exists():
        with np.load(split_path) as existing:
            if set(existing.files) != set(split) or any(not np.array_equal(existing[k], split[k]) for k in split):
                raise ValueError("Existing split differs from planned immutable split")
    else:
        np.savez(split_path, **split)
    write_csv(data / "split_manifest.csv", ({"source_index": int(i), "split": k,
              "label": int(labels[i]), "class": CLASSES[labels[i]]}
              for k, indices in split.items() for i in indices))
    # Statistics are fitted exclusively on the training subset.
    pixels = train.data[split["train"]].astype(np.float64) / 255
    stats = {"mean": pixels.mean(axis=(0, 1, 2)).tolist(),
             "std": pixels.std(axis=(0, 1, 2)).tolist()}
    del pixels
    write_json(data / "metadata.json", {
        "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "split_seed": 20261201, "classes": CLASSES,
        "counts": {**{k: len(v) for k, v in split.items()}, "test": 10000},
        "normalization": stats, "dataset_sha256": sha256(target),
        "split_sha256": sha256(data / "splits.npz"),
        "test_policy": "No test metrics before freeze.json; no tuning on test.",
    })
    write_json(ROOT / "results" / "environment.json", environment())
    print(json.dumps({k: len(v) for k, v in split.items()}), flush=True)


if __name__ == "__main__":
    prepare()

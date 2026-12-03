"""Audit shapes, label balance, indices and exact duplicate image hashes."""
from __future__ import annotations

from collections import Counter
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import CLASSES, ROOT, write_csv, write_json
from .plot import save_figure


def audit_data():
    with np.load(ROOT / "data" / "cifar10.npz") as source:
        images, labels = source["train_images"], source["train_labels"]
        test_images, test_labels = source["test_images"], source["test_labels"]
    with np.load(ROOT / "data" / "splits.npz") as source:
        splits = {k: source[k] for k in source.files}
    assert images.shape == (50000, 32, 32, 3) and test_images.shape == (10000, 32, 32, 3)
    assert images.dtype == np.uint8 and test_images.dtype == np.uint8
    assert set(labels.tolist()) == set(range(10)) and set(test_labels.tolist()) == set(range(10))
    assert len(np.unique(np.concatenate(list(splits.values())))) == 50000
    hashes = [hashlib.sha256(im.tobytes()).hexdigest() for im in images]
    test_hashes = [hashlib.sha256(im.tobytes()).hexdigest() for im in test_images]
    hashed = {name: {hashes[i] for i in ids} for name, ids in splits.items()}
    counts = []
    for name, ids in splits.items():
        for c in range(10):
            counts.append({"split": name, "class_id": c, "class": CLASSES[c], "count": int((labels[ids] == c).sum())})
    for c in range(10):
        counts.append({"split": "test", "class_id": c, "class": CLASSES[c], "count": int((test_labels == c).sum())})
    write_csv(ROOT / "data" / "class_counts.csv", counts)
    duplicate_groups = {h: n for h, n in Counter(hashes).items() if n > 1}
    overlapping = []
    for a, b in [("train", "validation"), ("train", "calibration"), ("validation", "calibration")]:
        overlapping.append({"split_a": a, "split_b": b, "shared_unique_image_hashes": len(hashed[a] & hashed[b])})
    write_json(ROOT / "data" / "audit.json", {
        "shape_and_dtype_checks": "passed", "label_checks": "passed", "source_index_disjoint": True,
        "development_duplicate_image_groups": len(duplicate_groups),
        "development_duplicate_excess_images": sum(n - 1 for n in duplicate_groups.values()),
        "exact_image_overlap_between_development_splits": overlapping,
        "official_train_test_shared_image_hashes": len(set(hashes) & set(test_hashes)),
        "policy": "Audit only; no changes based on test outcomes. Near duplicates not measured by exact hash."})
    selected = []
    for c in range(10):
        selected.extend(splits["train"][labels[splits["train"]] == c][:6])
    selected = np.array(selected)
    directory = ROOT / "results" / "data_figures"
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory / "sample_grid_data.npz", images=images[selected], labels=labels[selected], source_indices=selected)
    fig, axes = plt.subplots(10, 6, figsize=(9, 13), constrained_layout=True)
    for ax, ix in zip(axes.flat, selected):
        ax.imshow(images[ix], interpolation="nearest")
        ax.set_title(f"{CLASSES[labels[ix]]} / {ix}", fontsize=8)
        ax.axis("off")
    save_figure(fig, directory / "training_samples")
    write_json(directory / "data_sources.json", {"training_samples": "sample_grid_data.npz", "balance": "../../data/class_counts.csv"})
    print(json.dumps(json.loads((ROOT / "data" / "audit.json").read_text(encoding="utf-8"))), flush=True)


if __name__ == "__main__":
    audit_data()

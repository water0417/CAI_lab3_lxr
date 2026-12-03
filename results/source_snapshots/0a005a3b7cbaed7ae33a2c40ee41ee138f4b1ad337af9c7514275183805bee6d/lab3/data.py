from __future__ import annotations

import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision.transforms import RandAugment

from .common import ROOT, write_csv


class CIFARSubset(Dataset):
    def __init__(self, images, labels, indices):
        self.images = torch.from_numpy(np.ascontiguousarray(images[indices].transpose(0, 3, 1, 2)))
        self.labels = torch.tensor(labels[indices], dtype=torch.long)
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index], int(self.indices[index])


def subset_indices(config, labels, indices):
    rng = np.random.default_rng(config.get("data_seed", 20261201))
    selected = []
    fraction = config.get("fraction", 1.)
    imbalance = config.get("imbalance", 1.)
    for c in range(10):
        candidates = indices[labels[indices] == c]
        # Nested subsets use one class-specific order independent of requested fraction.
        candidates = rng.permutation(candidates)
        n = max(1, int(len(candidates) * fraction * imbalance ** (-c / 9)))
        selected.extend(candidates[:n])
    return np.array(sorted(selected), dtype=np.int64)


def load_datasets(config, output=None, include_test=False):
    with np.load(ROOT / "data" / "cifar10.npz") as f:
        images, labels = f["train_images"], f["train_labels"]
        if include_test:
            test_images, test_labels = f["test_images"], f["test_labels"]
    with np.load(ROOT / "data" / "splits.npz") as f:
        splits = {k: f[k] for k in f.files}
    indices = subset_indices(config, labels, splits["train"])
    noisy = labels.copy()
    rng = np.random.default_rng(config.get("data_seed", 20261201) + 1)
    chosen = rng.permutation(indices)[:int(len(indices) * config.get("noise", 0.))]
    if len(chosen):
        noisy[chosen] = (noisy[chosen] + rng.integers(1, 10, len(chosen))) % 10
    if output:
        write_csv(output / "training_manifest.csv", ({"source_index": int(i), "clean_label": int(labels[i]),
                   "training_label": int(noisy[i]), "corrupted": int(labels[i] != noisy[i])} for i in indices))
    datasets = {"train": CIFARSubset(images, noisy, indices),
                "validation": CIFARSubset(images, labels, splits["validation"]),
                "calibration": CIFARSubset(images, labels, splits["calibration"])}
    if include_test:
        datasets["test"] = CIFARSubset(test_images, test_labels, np.arange(len(test_labels)))
    return datasets


def loaders(datasets, config):
    result = {}
    for number, (key, ds) in enumerate(datasets.items()):
        sampler = RandomSampler(ds, generator=torch.Generator().manual_seed(config["seed"])) if key == "train" else None
        # Keep worker base-seed draws separate from model/augmentation RNG and sampler.
        result[key] = DataLoader(ds, batch_size=config["batch_size"], sampler=sampler, shuffle=False,
                                generator=torch.Generator().manual_seed(config["seed"] + 10000 + number),
                                num_workers=config.get("workers", 0), pin_memory=torch.cuda.is_available(),
                                persistent_workers=config.get("workers", 0) > 0)
    return result


class BatchTransform:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        stats = json.loads((ROOT / "data" / "metadata.json").read_text(encoding="utf-8"))["normalization"]
        self.mean = torch.tensor(stats["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(stats["std"], device=device).view(1, 3, 1, 1)
        self.rand = RandAugment(num_ops=2, magnitude=config.get("rand_magnitude", 9))

    def __call__(self, x, training=False):
        aug = self.config.get("augmentation", "basic")
        # RandAugment draws an independent policy for each image.
        if training and "randaugment" in aug:
            x = torch.stack([self.rand(im) for im in x])
        x = x.to(self.device, non_blocking=True).float().div_(255.)
        if training and aug != "none":
            n, _, h, w = x.shape
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            offsets = torch.randint(0, 9, (n, 2), device=self.device)
            rows = torch.arange(h, device=self.device)[None, :] + offsets[:, 0, None]
            cols = torch.arange(w, device=self.device)[None, :] + offsets[:, 1, None]
            x = x[torch.arange(n, device=self.device)[:, None, None], :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
            flip = torch.rand(n, device=self.device) < .5
            x[flip] = x[flip].flip(-1)
        size = self.config.get("image_size", 32)
        if size != 32:
            x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        if training and "erasing" in aug:
            n, _, h, w = x.shape
            for i in torch.where(torch.rand(n, device=self.device) < .5)[0]:
                area = float(torch.empty((), device=self.device).uniform_(.02, .25)) * h * w
                ratio = float(torch.empty((), device=self.device).uniform_(.3, 3.3))
                rh, rw = min(h, max(1, round((area * ratio) ** .5))), min(w, max(1, round((area / ratio) ** .5)))
                top, left = int(torch.randint(h - rh + 1, (1,))), int(torch.randint(w - rw + 1, (1,)))
                x[i, :, top:top + rh, left:left + rw] = 0
        return x.contiguous()


def mixed_batch(x, labels, config):
    aug = config.get("augmentation", "basic")
    targets = F.one_hot(labels, 10).float()
    if "mixup" not in aug and "cutmix" not in aug:
        return x, targets
    alpha = config.get("mix_alpha", 1. if "cutmix" in aug else .2)
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(len(x), device=x.device)
    if "cutmix" in aug:
        h, w = x.shape[-2:]
        cut_ratio = (1 - lam) ** .5
        cy, cx = np.random.randint(h), np.random.randint(w)
        rh, rw = int(h * cut_ratio), int(w * cut_ratio)
        y1, y2 = max(0, cy - rh // 2), min(h, cy + rh // 2)
        x1, x2 = max(0, cx - rw // 2), min(w, cx + rw // 2)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
    else:
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * targets + (1 - lam) * targets[perm]

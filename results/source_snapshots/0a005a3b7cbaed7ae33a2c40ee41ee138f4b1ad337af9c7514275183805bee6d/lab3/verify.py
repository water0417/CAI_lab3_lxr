"""Prove restart equivalence on explicitly synthetic data; no performance claim."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from .common import ROOT, write_csv, write_json
from .data import CIFARSubset
from .train import load_checkpoint, train


def verify_restart():
    result = {"dataset": "synthetic random images/labels, engineering verification only",
              "device": "cpu", "comparison": "uninterrupted2epochs vs interrupted1+resumed1"}
    config = {"id": "reference", "model": "cnn", "epochs": 2, "batch_size": 8, "lr": .01,
              "augmentation": "basic", "scheduler": "cosine", "warmup": 0, "seed": 123,
              "threads": 4, "workers": 0, "device": "cpu", "amp": False, "ema": True,
              "purpose": "verification", "loss": "ce"}
    rng = np.random.default_rng(7)
    images = rng.integers(0, 256, (40, 32, 32, 3), dtype=np.uint8)
    labels = np.arange(40) % 10

    def synthetic(_config, output=None):
        if output:
            write_csv(output / "training_manifest.csv", ({"source_index": i, "clean_label": int(labels[i]),
                      "training_label": int(labels[i]), "corrupted": 0} for i in range(20)))
        return {"train": CIFARSubset(images, labels, np.arange(20)),
                "validation": CIFARSubset(images, labels, np.arange(20, 40))}

    with tempfile.TemporaryDirectory(prefix="lab3_restart_") as directory:
        root = Path(directory)
        (root / "data").mkdir()
        np.savez(root / "data" / "splits.npz", train=np.arange(20), validation=np.arange(20, 40))
        write_json(root / "data" / "metadata.json", {"normalization": {"mean": [.5]*3, "std": [.5]*3}})
        with patch("lab3.train.ROOT", root), patch("lab3.data.ROOT", root), \
             patch("lab3.train.load_datasets", synthetic), patch("lab3.plot.plot_run", lambda _: None), \
             patch("lab3.report.refresh", lambda: None):
            train(config)
            interrupted = {**deepcopy(config), "id": "interrupted"}
            train(interrupted, stop_after_epoch=1)
            train(interrupted, resume=True)
        a = load_checkpoint(root / "runs" / "reference" / "checkpoints" / "last.pt")
        b = load_checkpoint(root / "runs" / "interrupted" / "checkpoints" / "last.pt")
        result["model_state_exact_equal"] = all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
        result["ema_state_exact_equal"] = all(torch.equal(a["ema"][key], b["ema"][key]) for key in a["ema"])
        result["scheduler_equal"] = a["scheduler"] == b["scheduler"]
        result["rng_equal"] = torch.equal(a["rng"]["torch"], b["rng"]["torch"])
        result["lr_equal"] = [g["lr"] for g in a["optimizer"]["param_groups"]] == [g["lr"] for g in b["optimizer"]["param_groups"]]
        result["history_metrics_exact_equal"] = all(
            all(x[key] == y[key] for key in ["train_loss", "train_accuracy", "validation_loss", "validation_accuracy", "lr_head", "lr_backbone"])
            for x, y in zip(a["history"], b["history"]))
        result["all_passed"] = all(v for k, v in result.items() if k.endswith(("equal", "passed")))
    write_json(ROOT / "results" / "verification.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not result["all_passed"]:
        raise AssertionError("Restart equivalence check failed")


if __name__ == "__main__":
    verify_restart()

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_everything(seed, threads=8):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def environment():
    import torchvision
    return {
        "recorded_at": datetime.now().astimezone().isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def source_manifest():
    paths = sorted((ROOT / "lab3").glob("*.py")) + [ROOT / "requirements.txt"]
    files = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in paths if p.exists()}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    training_files = {name: digest for name, digest in files.items()
                      if name in ["lab3/common.py", "lab3/data.py", "lab3/models.py", "lab3/train.py", "lab3/metrics.py", "requirements.txt"]}
    training_hash = hashlib.sha256(json.dumps(training_files, sort_keys=True).encode()).hexdigest()
    return {"files": files, "combined_sha256": combined, "training_sha256": training_hash}

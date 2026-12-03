"""Measure precision at matched 32/96 input shapes; no classification claims."""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from lab3.common import seed_everything, write_json
from lab3.models import build_model
from lab3.train import autocast_context, loss_function, make_grad_scaler

seed_everything(42, 8)
rows = []
for size in [32, 96]:
    for amp in [False, True]:
        cfg = {"model": "resnet18", "stem": "transfer7", "amp": amp}
        model = build_model(cfg).cuda().train()
        opt = torch.optim.SGD(model.parameters(), .01)
        scaler = make_grad_scaler(amp)
        x = torch.randn(128, 3, size, size, device="cuda")
        y = torch.eye(10, device="cuda")[torch.arange(128, device="cuda") % 10]
        durations = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(16):
            torch.cuda.synchronize()
            started = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with autocast_context(cfg, torch.device("cuda")):
                loss = loss_function(model(x), y, cfg)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            if i >= 4:
                durations.append(time.perf_counter() - started)
        rows.append({"image_size": size, "amp": amp, "batch_size": 128,
                     "median_train_step_seconds": float(np.median(durations)),
                     "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                     "scope": "synthetic training microbenchmark; excludes data pipeline and validation"})
        print(rows[-1], flush=True)
        del model, opt, x, y, scaler
        torch.cuda.empty_cache()
write_json(ROOT / "results" / "resolution_precision_benchmark.json", rows)

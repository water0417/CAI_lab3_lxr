"""Single command interface for local and AutoDL execution."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from .common import ROOT, environment, seed_everything, write_csv, write_json


def benchmark(device="auto", steps=12, precision="auto"):
    from .models import build_model
    from .train import autocast_context, loss_function, make_grad_scaler
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
    seed_everything(42, 4 if device.type == "cpu" else 8)
    records = []
    for name in ["cnn", "resnet18", "mobilenet"]:
        precisions = [False, True] if precision == "both" or (precision == "auto" and device.type == "cuda") else [precision == "amp"]
        for amp in precisions:
            config = {"model": name, "amp": amp}
            model = build_model(config).to(device).train()
            optimizer = torch.optim.SGD(model.parameters(), .01)
            batch = 32 if device.type == "cpu" else 128
            x = torch.randn(batch, 3, 32, 32, device=device)
            y = torch.eye(10, device=device)[torch.arange(batch, device=device) % 10]
            scaler = make_grad_scaler(amp and device.type == "cuda")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            durations = []
            try:
                for iteration in range(steps + 3):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    started = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    with autocast_context(config, device):
                        loss = loss_function(model(x), y, config)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    if iteration >= 3:
                        durations.append(time.perf_counter() - started)
                median = float(np.median(durations))
                records.append({"model": name, "device": str(device), "amp": amp, "batch_size": batch,
                                "median_train_step_seconds": median, "images_per_second": batch / median,
                                "estimated_train_only_seconds_45000": 45000 / batch * median,
                                "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                                "status": "ok", "note": "Synthetic benchmark; excludes augmentation, validation, I/O; no accuracy claim"})
            except (RuntimeError, TypeError) as error:
                records.append({"model": name, "device": str(device), "amp": amp, "batch_size": batch,
                                "status": "unsupported_or_failed", "error": str(error)})
            write_json(ROOT / "results" / f"benchmark_{device.type}.json", {"environment": environment(), "complete": False, "records": records})
            print(json.dumps(records[-1]), flush=True)
            del model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_json(ROOT / "results" / f"benchmark_{device.type}.json", {"environment": environment(), "complete": True, "records": records})


def run_suite(stage, group=None):
    from .train import train
    paths = sorted((ROOT / "configs" / stage).glob("*.json"))
    if not paths:
        raise ValueError(f"No configurations for stage {stage}")
    for path in paths:
        config = json.loads(path.read_text(encoding="utf-8"))
        if group and config["group"] != group:
            continue
        try:
            train(config, resume=True)
        except Exception as error:
            directory = ROOT / "runs" / config["id"]
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
            raise


def audit():
    from .common import sha256
    rows = []
    for path in sorted((ROOT / "runs").glob("*/summary.json")):
        directory = path.parent
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        required = ["config.json", "environment.json", "history.csv", "training_manifest.csv", "status.json",
                    "validation_predictions.npz", "validation_metrics.json", "checkpoints/best.pt", "checkpoints/last.pt",
                    "figures/training_curves.png", "figures/training_curves.svg", "figures/data_sources.json"]
        missing = [name for name in required if not (directory / name).exists()]
        rows.append({"id": config["id"], "purpose": config["purpose"], "missing": ";".join(missing),
                     "complete": not missing, "best_checkpoint_sha256": sha256(directory / "checkpoints" / "best.pt")})
    write_csv(ROOT / "results" / "artifact_audit.csv", rows,
              ["id", "purpose", "missing", "complete", "best_checkpoint_sha256"])
    print(json.dumps({"completed_runs": len(rows), "incomplete_artifact_sets": sum(not row["complete"] for row in rows)}))
    if any(not row["complete"] for row in rows):
        raise RuntimeError("Missing artifacts; see results/artifact_audit.csv")


def all_stages():
    if not torch.cuda.is_available():
        raise RuntimeError("Full experiment requires the configured CUDA GPU")
    from .prepare import prepare
    from .plan import create_plan
    from .report import refresh
    from .select import select_combinations, select_final
    from .evaluate import evaluate_all, freeze_protocol
    if not (ROOT / "data" / "metadata.json").exists():
        prepare()
    from .audit_data import audit_data
    if not (ROOT / "data" / "audit.json").exists():
        audit_data()
    if not (ROOT / "configs" / "manifest.json").exists():
        create_plan()
    refresh()
    benchmark_path = ROOT / "results" / "benchmark_cuda.json"
    if not benchmark_path.exists() or not json.loads(benchmark_path.read_text(encoding="utf-8")).get("complete", False):
        benchmark("cuda")
    run_suite("screen")
    if not (ROOT / "results" / "combination_selection.json").exists():
        select_combinations()
    run_suite("confirm")
    if not (ROOT / "results" / "final_selection.json").exists():
        select_final()
    for stage in ["ablation", "repeat", "distillation", "wall_clock"]:
        if list((ROOT / "configs" / stage).glob("*.json")):
            run_suite(stage)
    audit()
    if not (ROOT / "results" / "freeze.json").exists():
        freeze_protocol()
    evaluate_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["prepare", "audit-data", "plan", "report", "doctor", "select-combinations", "select-final", "freeze", "evaluate", "audit", "all"]:
        sub.add_parser(command)
    p = sub.add_parser("train")
    p.add_argument("config", type=Path)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("suite")
    p.add_argument("stage", choices=["screen", "confirm", "ablation", "repeat", "distillation", "wall_clock"])
    p.add_argument("--group")
    p = sub.add_parser("plot")
    p.add_argument("run", help="ID or all")
    p = sub.add_parser("benchmark")
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--precision", choices=["auto", "fp32", "amp", "both"], default="auto")
    args = parser.parse_args()
    if args.command == "doctor":
        write_json(ROOT / "results" / "environment.json", environment())
        print(json.dumps(environment(), indent=2))
    elif args.command == "prepare":
        from .prepare import prepare
        prepare()
    elif args.command == "plan":
        from .plan import create_plan
        create_plan()
    elif args.command == "audit-data":
        from .audit_data import audit_data
        audit_data()
    elif args.command == "train":
        from .train import train
        train(json.loads(args.config.read_text(encoding="utf-8")), args.resume)
    elif args.command == "suite":
        run_suite(args.stage, args.group)
    elif args.command == "benchmark":
        benchmark(args.device, args.steps, args.precision)
    elif args.command == "report":
        from .report import refresh
        refresh()
    elif args.command == "plot":
        from .plot import plot_run, replot_auxiliary
        paths = sorted((ROOT / "runs").glob("*")) if args.run == "all" else [ROOT / "runs" / args.run]
        for path in paths:
            if path.is_dir():
                plot_run(path)
                replot_auxiliary(path)
        from .compare import plot_comparisons
        plot_comparisons()
        if args.run == "all":
            from .plot import plot_predictions, replot_data_figures
            replot_data_figures()
            for source in (ROOT / "results" / "ensemble").glob("*_predictions.npz"):
                plot_predictions(source, source.parent / source.name.replace("_predictions.npz", ""))
    elif args.command == "select-combinations":
        from .select import select_combinations
        select_combinations()
    elif args.command == "select-final":
        from .select import select_final
        select_final()
    elif args.command == "freeze":
        from .evaluate import freeze_protocol
        freeze_protocol()
    elif args.command == "evaluate":
        from .evaluate import evaluate_all
        evaluate_all()
    elif args.command == "audit":
        audit()
    elif args.command == "all":
        all_stages()


if __name__ == "__main__":
    main()

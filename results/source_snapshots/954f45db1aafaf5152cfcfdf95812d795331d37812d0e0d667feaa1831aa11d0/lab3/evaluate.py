"""Frozen final evaluation: logits, calibration, TTA, ensemble and statistics."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import t as student_t
import torch

from .common import ROOT, environment, seed_everything, sha256, source_manifest, write_csv, write_json
from .data import BatchTransform, load_datasets, loaders
from .metrics import classification, paired_comparison
from .models import build_model
from .train import load_checkpoint, predict, save_predictions


def freeze_protocol():
    target = ROOT / "results" / "freeze.json"
    if target.exists():
        raise ValueError("An immutable final protocol already exists")
    final_path = ROOT / "results" / "final_selection.json"
    if not final_path.exists():
        raise ValueError("Validation-only final selection must be completed first")
    final = json.loads(final_path.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "configs" / "manifest.json").read_text(encoding="utf-8"))
    planned = [ROOT / "configs" / "screen" / (c["id"] + ".json") for c in manifest["experiments"]]
    for stage in ["confirm", "repeat", "ablation", "distillation", "wall_clock"]:
        planned.extend(sorted((ROOT / "configs" / stage).glob("*.json")))
    missing, records = [], []
    for config_path in planned:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        run = ROOT / "runs" / config["id"]
        if not (run / "summary.json").exists():
            missing.append(config["id"])
            continue
        if config.get("purpose") != "formal":
            continue
        records.append({"id": config["id"], "config_sha256": sha256(run / "config.json"),
                        "checkpoint_sha256": sha256(run / "checkpoints" / "best.pt")})
    if missing:
        raise ValueError(f"Incomplete required experiments: {missing}")
    ranked = []
    candidate_names=list(dict.fromkeys(["F00_baseline", "F01_best_single", "F02_combination", final["selected_run"], "I_student_kd"]))
    for name in candidate_names:
        summary = json.loads((ROOT / "runs" / name / "summary.json").read_text(encoding="utf-8"))
        ranked.append((name, summary["validation"]["accuracy"]))
    # Greedy validation-only equal-weight ensemble, keeping only improvements.
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    members = [ranked[0][0]]
    first = np.load(ROOT / "runs" / members[0] / "validation_predictions.npz")
    labels, ids = first["labels"], first["source_indices"]
    total = softmax(first["logits"], axis=1)
    best = float((total.argmax(1) == labels).mean())
    decisions = []
    for name, _ in ranked[1:]:
        item = np.load(ROOT / "runs" / name / "validation_predictions.npz")
        assert np.array_equal(ids, item["source_indices"]) and np.array_equal(labels, item["labels"])
        candidate = total + softmax(item["logits"], axis=1)
        accuracy = float((candidate.argmax(1) == labels).mean())
        # Always evaluate one genuine two-model ensemble; report negative gains honestly.
        accepted = len(members) == 1 or accuracy > best
        decisions.append({"candidate": name, "validation_accuracy": accuracy, "accepted": accepted})
        if accepted:
            total, best = candidate, accuracy
            members.append(name)
    protocol = {"schema_version": 1, "frozen_at":datetime.now().astimezone().isoformat(), "selection_basis": "validation only",
                "runs": records, "final_run": final["selected_run"], "ensemble_members": members,
                "ensemble_validation_accuracy": best, "ensemble_selection": decisions,
                "tta": "average probabilities of identity and horizontal flip",
                "calibration": "positive scalar temperature; independent 2000-image calibration set",
                "calibration_models":list(dict.fromkeys(["F00_baseline",final["selected_run"],"I_student_standalone","I_student_kd"])),
                "robustness_models": ["F00_baseline", final["selected_run"]],
                "corruptions": {"gaussian_noise": [.03, .06, .1], "blur": [.5, 1., 1.5],
                                "brightness": [.8, .6, .4], "contrast": [.8, .6, .4]},
                "corruption_seed": 20261201, "ece_bins": 15,
                "paired_comparisons": [["F00_baseline", final["selected_run"]], ["I_student_standalone", "I_student_kd"]],
                "bootstrap_repetitions": 2000, "multiple_testing": "Holm correction of planned McNemar tests",
                "split_sha256": sha256(ROOT / "data" / "splits.npz"),
                "dataset_sha256": sha256(ROOT / "data" / "cifar10.npz"),
                "preprocessing_metadata_sha256":sha256(ROOT/"data/metadata.json"),
                "final_selection_sha256":sha256(final_path),
                "training_core_sha256": source_manifest()["training_sha256"],
                "evaluation_code_sha256": sha256(Path(__file__)),
                "analysis_code_sha256": sha256(ROOT/"lab3/analysis.py"),
                "source_bundle_sha256": source_manifest()["combined_sha256"],
                "explanations": {"selection":"first six correct and six most confident errors per model",
                                 "target":"saved predicted class; FP32 gradients",
                                 "matched_comparison":"baseline and student additionally use final model sample indices in the same order",
                                 "interpretation":"qualitative; independently normalized CAMs are not absolute cross-model scores"},
                "test_use": "Final reporting only. Do not alter selection based on test results."}
    write_json(target, protocol)
    print(f"Frozen {len(records)} checkpoints; ensemble={members}", flush=True)


def validated_protocol():
    path = ROOT / "results" / "freeze.json"
    if not path.exists():
        raise ValueError("Run freeze after all selection and required experiments; test access is locked")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    for field,relative in [("preprocessing_metadata_sha256","data/metadata.json"),("final_selection_sha256","results/final_selection.json")]:
        if protocol.get(field) and sha256(ROOT/relative)!=protocol[field]:
            raise ValueError(f"Frozen artifact changed: {relative}")
    if protocol.get("training_core_sha256") and protocol["training_core_sha256"]!=source_manifest()["training_sha256"]:
        raise ValueError("Frozen training/inference core source changed")
    if protocol["split_sha256"] != sha256(ROOT / "data" / "splits.npz"):
        raise ValueError("Frozen split changed")
    if protocol.get("dataset_sha256") and protocol["dataset_sha256"] != sha256(ROOT / "data" / "cifar10.npz"):
        raise ValueError("Frozen dataset changed")
    for record in protocol["runs"]:
        path = ROOT / "runs" / record["id"]
        if sha256(path / "config.json") != record["config_sha256"] or sha256(path / "checkpoints" / "best.pt") != record["checkpoint_sha256"]:
            raise ValueError(f"Frozen artifact changed: {record['id']}")
    return protocol


def load_run(identifier, device=None):
    path = ROOT / "runs" / identifier
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if device is None and config.get("device") == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA run requires CUDA evaluation; refusing silent CPU/precision changes")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = load_checkpoint(path / "checkpoints" / "best.pt", device)
    model = build_model({**config, "pretrained": False}).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return path, config, model, device


def timing(model, transform, loader, config, device):
    from .train import autocast_context
    x = transform(next(iter(loader))[0])
    batch = x.shape[0]
    samples = []
    with torch.inference_mode():
        for _ in range(10):
            with autocast_context(config, device):
                model(x)
        for _ in range(30):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with autocast_context(config, device):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append(time.perf_counter() - started)
    return {"batch_size": batch, "image_size": config.get("image_size", 32), "device": str(device),
            "amp": config.get("amp", False), "warmup_batches": 10, "measured_batches": 30,
            "median_batch_seconds": float(np.median(samples)),
            "median_amortized_ms_per_image": float(np.median(samples) * 1000 / batch),
            "batch_seconds": samples, "note": "Forward only; amortized batch throughput, not batch1 latency."}


def evaluate_all():
    protocol = validated_protocol()
    for record in protocol["runs"]:
        identifier = record["id"]
        path, config, model, device = load_run(identifier)
        write_json(path / "evaluation_environment.json", {**environment(), "device": str(device),
                   "freeze_sha256": sha256(ROOT / "results" / "freeze.json")})
        seed_everything(config["seed"], config.get("threads", 8))
        datasets = load_datasets(config, include_test=True)
        test_loaders = loaders({k: datasets[k] for k in ["test", "calibration"]}, config)
        transform = BatchTransform(config, device)
        logits, labels, ids = predict(model, test_loaders["test"], transform, config, device)
        save_predictions(path / "test_predictions.npz", logits, labels, ids)
        write_json(path / "test_metrics.json", classification(logits, labels))
        write_json(path / "inference_timing.json", timing(model, transform, test_loaders["test"], config, device))
        if identifier in set(protocol["ensemble_members"] + [protocol["final_run"], "F00_baseline", "I_student_kd"]):
            tta, _, _ = predict(model, test_loaders["test"], transform, config, device, tta=True)
            save_predictions(path / "test_tta_predictions.npz", tta, labels, ids)
            write_json(path / "test_tta_metrics.json", classification(tta, labels))
        if identifier in protocol.get("calibration_models",[protocol["final_run"], "F00_baseline"]):
            calibration, cy, ci = predict(model, test_loaders["calibration"], transform, config, device)
            save_predictions(path / "calibration_predictions.npz", calibration, cy, ci)
            # Bounded log-temperature ensures a strictly positive scalar.
            result = minimize_scalar(lambda t: classification(calibration / np.exp(t), cy)["nll"],
                                     bounds=(-4, 4), method="bounded")
            temperature = float(np.exp(result.x))
            write_json(path / "temperature.json", {"temperature": temperature, "fit_split": "calibration",
                       "optimizer_success": bool(result.success), "calibration_nll": float(result.fun)})
            save_predictions(path / "test_calibrated_predictions.npz", logits / temperature, labels, ids)
            write_json(path / "test_calibrated_metrics.json", classification(logits / temperature, labels))
        from .plot import plot_run
        plot_run(path)
        summary=json.loads((path/"summary.json").read_text(encoding="utf-8"))
        summary["test_evaluated"]=True
        summary["test"]=classification(logits,labels)
        write_json(path/"summary.json",summary)
        status=json.loads((path/"status.json").read_text(encoding="utf-8"))
        status["test_evaluated"]=True
        write_json(path/"status.json",status)
        write_json(path / "test_status.json", {"state": "completed", "freeze_sha256": sha256(ROOT / "results" / "freeze.json")})
        from .report import refresh
        refresh()
        print(f"TEST {identifier}: {classification(logits, labels)['accuracy']:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ensemble(protocol)
    statistics(protocol)
    from .analysis import explain_and_corrupt
    explain_and_corrupt(protocol)
    from .compare import plot_comparisons
    plot_comparisons()
    from .report import refresh
    refresh()


def ensemble(protocol):
    members = protocol["ensemble_members"]
    directory = ROOT / "results" / "ensemble"
    directory.mkdir(exist_ok=True)
    for split in ["test", "test_tta"]:
        probabilities, details = [], []
        for identifier in members:
            source = np.load(ROOT / "runs" / identifier / f"{split}_predictions.npz")
            if probabilities:
                assert np.array_equal(source["source_indices"], ids) and np.array_equal(source["labels"], labels)
            ids, labels = source["source_indices"], source["labels"]
            probabilities.append(softmax(source["logits"], axis=1))
        logits = np.log(np.maximum(np.mean(probabilities, axis=0), 1e-12))
        save_predictions(directory / f"{split}_predictions.npz", logits, labels, ids)
        write_json(directory / f"{split}_metrics.json", classification(logits, labels))
        for i, a in enumerate(members):
            for j in range(i + 1, len(members)):
                pa, pb = probabilities[i].argmax(1), probabilities[j].argmax(1)
                details.append({"member_a": a, "member_b": members[j], "split": split,
                                "disagreement_rate": float((pa != pb).mean()),
                                "both_wrong_rate": float(((pa != labels) & (pb != labels)).mean()),
                                "a_only_correct": int(((pa == labels) & (pb != labels)).sum()),
                                "b_only_correct": int(((pb == labels) & (pa != labels)).sum())})
        write_csv(directory / f"{split}_complementarity.csv", details,
                  ["member_a", "member_b", "split", "disagreement_rate", "both_wrong_rate", "a_only_correct", "b_only_correct"])
        from .plot import plot_predictions
        plot_predictions(directory / f"{split}_predictions.npz", directory / split)
    write_json(directory / "members.json", {"members": members, "selection_basis": "validation only", "weights": "equal"})


def statistics(protocol):
    comparisons = []
    for a, b in protocol["paired_comparisons"]:
        first, second = np.load(ROOT / "runs" / a / "test_predictions.npz"), np.load(ROOT / "runs" / b / "test_predictions.npz")
        assert np.array_equal(first["source_indices"], second["source_indices"])
        assert np.array_equal(first["labels"], second["labels"])
        comparisons.append({"a": a, "b": b, **paired_comparison(first["logits"], second["logits"], first["labels"],
                            bootstrap=protocol["bootstrap_repetitions"])})
    order = np.argsort([row["mcnemar_exact_p"] for row in comparisons])
    previous = 0.
    for rank, ix in enumerate(order):
        previous = min(1., max(previous, (len(comparisons) - rank) * comparisons[ix]["mcnemar_exact_p"]))
        comparisons[ix]["mcnemar_holm_p"] = previous
    write_json(ROOT / "results" / "paired_statistics.json", comparisons)
    rows = []
    for label in ["baseline", "final"]:
        values = []
        for seed in [43, 44, 45]:
            metrics = json.loads((ROOT / "runs" / f"R_{label}_seed{seed}" / "test_metrics.json").read_text(encoding="utf-8"))
            values.append(metrics["accuracy"])
        mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
        margin = float(student_t.ppf(.975, len(values) - 1) * sd / len(values) ** .5)
        rows.append({"model": label, "seeds": "43,44,45", "mean_accuracy": mean, "sample_std": sd,
                     "training_seed_mean_ci_lower": max(0., mean - margin), "training_seed_mean_ci_upper": min(1., mean + margin),
                     "note": "t interval across three training seeds; small-n estimate; separate from test-sample bootstrap"})
    write_csv(ROOT / "results" / "seed_statistics.csv", rows)

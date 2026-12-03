"""Aggregate comparison tables and figures from saved results only."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import ROOT, write_csv, write_json
from .plot import save_figure


def comparison_data():
    records = []
    for path in sorted((ROOT / "runs").glob("*/summary.json")):
        c = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        s = json.loads(path.read_text(encoding="utf-8"))
        if c.get("purpose") not in ["formal", "screening"]:
            continue
        test_path = path.parent / "test_metrics.json"
        test = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else None
        timing_path = path.parent / "inference_timing.json"
        timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else None
        environment_path = path.parent / "environment.json"
        execution = json.loads(environment_path.read_text(encoding="utf-8")) if environment_path.exists() else {}
        records.append({"id": c["id"], "group": c["group"], "purpose": c["purpose"], "model": c["model"],
                        "pretrained": c.get("pretrained", False), "image_size": c.get("image_size", 32),
                        "attention": c.get("attention", "none"), "augmentation": c.get("augmentation", "basic"),
                        "loss": c.get("loss", "ce"), "fraction": c.get("fraction", 1.), "noise": c.get("noise", 0.),
                        "imbalance": c.get("imbalance", 1.), "patience": c.get("patience", 0), "seed": c["seed"],
                        "epochs": s["completed_epochs"], "parameters": s["parameters"],
                        "elapsed_seconds": s["elapsed_seconds"], "validation_accuracy": s["validation"]["accuracy"],
                        "test_accuracy": test["accuracy"] if test else None,
                        "test_macro_f1": test["macro_f1"] if test else None,
                        "amortized_inference_ms": timing["median_amortized_ms_per_image"] if timing else None,
                        "training_shared_gpu": execution.get("shared_gpu_training", False),
                        "concurrent_cuda_jobs_limit": execution.get("concurrent_cuda_jobs_limit", 1),
                        "config_source": f"runs/{c['id']}/config.json", "summary_source": f"runs/{c['id']}/summary.json"})
    if records:
        write_csv(ROOT / "results" / "comparison_data.csv", records)
    return records


def plot_comparisons(groups=None):
    records = comparison_data()
    if not records:
        return
    directory = ROOT / "results" / "comparison_figures"
    directory.mkdir(exist_ok=True)
    groups = groups or sorted({r["group"] for r in records})
    baseline_ids = {"attention": "A02_resnet", "augmentation": "A02_resnet", "augmentation_strength": "A02_resnet",
                    "loss": "A02_resnet", "schedule": "A02_resnet", "earlystop": "A02_resnet",
                    "ema": "A02_resnet", "precision": "A02_resnet", "interaction": "A02_resnet"}
    sources = {}
    for group in groups:
        subset = [r for r in records if r["group"] == group]
        if group in baseline_ids:
            anchor = next((r for r in records if r["id"] == baseline_ids[group]), None)
            if anchor:
                subset = [anchor] + subset
        if not subset:
            continue
        write_csv(directory / f"{group}_data.csv", subset)
        x = np.arange(len(subset))
        fig, axes = plt.subplots(1, 2, figsize=(max(10, min(17, len(subset)*1.1)), 5.8), constrained_layout=True)
        have_test = all(row["test_accuracy"] is not None for row in subset)
        offset = .14 if have_test else 0.
        validation = [100*r["validation_accuracy"] for r in subset]
        axes[0].scatter(x-offset, validation, s=48, marker="o", label="Validation", zorder=3)
        if have_test:
            testing = [100*r["test_accuracy"] for r in subset]
            axes[0].scatter(x+offset, testing, s=48, marker="s", label="Test", zorder=3)
        values=validation+(testing if have_test else [])
        lower=max(0.,np.floor(min(values)/5)*5-3)
        upper=min(102.,max(values)+max(2.,(max(values)-lower)*.2))
        axes[0].set(ylabel="Accuracy (%)", ylim=(lower,upper), title=f"{group}: classification (point scale)")
        if len(subset)<=10:
            for i,value in enumerate(validation):
                axes[0].annotate(f"{value:.2f}",(x[i]-offset,value),xytext=(-3,7),textcoords="offset points",fontsize=7,ha="right")
            if have_test:
                for i,value in enumerate(testing):
                    axes[0].annotate(f"{value:.2f}",(x[i]+offset,value),xytext=(3,-12),textcoords="offset points",fontsize=7,ha="left")
        axes[0].legend(loc="lower center",bbox_to_anchor=(.5,1.08),ncol=2,fontsize=9)
        axes[1].bar(x, [r["elapsed_seconds"]/60 for r in subset], color="#5b8e7d", width=.65)
        shared = any(r["training_shared_gpu"] for r in subset)
        axes[1].set(ylabel="Recorded training time (min)", title=f"{group}: observed time" + (" (shared GPU)" if shared else ""))
        for ax in axes:
            ax.set_xticks(x, [r["id"] for r in subset], rotation=65, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=.2)
        save_figure(fig, directory / group)
        sources[group] = {"data": f"{group}_data.csv", "source_table": "../comparison_data.csv",
                          "note": "Validation is selection data; test only after freeze. Shared-GPU observed times do not measure isolated model speed. Exclusive inference/timed experiments are separate."}
    if "data_efficiency" in groups:
        extra = [r for r in records if r["id"] in ["A04_transfer_scratch_32", "A05_transfer_pretrained_32"]]
        subset = [r for r in records if r["group"] == "data_efficiency"] + extra
        metric = "test_accuracy" if subset and all(r["test_accuracy"] is not None for r in subset) else "validation_accuracy"
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        for variant in ["scratch", "pretrained", "cutmix"]:
            selected = [r for r in subset if ("pretrained" if r["pretrained"] else "cutmix" if "cutmix" in r["augmentation"] else "scratch") == variant]
            selected.sort(key=lambda r: r["fraction"])
            if selected:
                ax.plot([100*r["fraction"] for r in selected], [100*r[metric] for r in selected], "o-", label=variant)
        ax.set(xlabel="Training data retained (%)", ylabel="Accuracy (%)", ylim=(0, 100), title=f"Data efficiency ({metric.split('_')[0]})")
        ax.legend()
        ax.grid(alpha=.2)
        save_figure(fig, directory / "data_efficiency_curves")
        write_csv(directory / "data_efficiency_curve_data.csv", subset)
        sources["data_efficiency_curves"] = {"data": "data_efficiency_curve_data.csv"}
    if "label_noise" in groups:
        subset = [r for r in records if r["group"] == "label_noise"]
        anchors = {"ce": "A02_resnet", "smooth": "D_smooth", "cutmix": "C_basic_cutmix", "earlystop": "E_earlystop"}
        metric = "test_accuracy" if subset and all(r["test_accuracy"] is not None for r in subset) else "validation_accuracy"
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        rows = []
        for method, anchor_id in anchors.items():
            values = [r for r in subset if r["id"].endswith("_" + method)]
            anchor = next((r for r in records if r["id"] == anchor_id), None)
            if anchor:
                values = [anchor] + values
            values.sort(key=lambda r: r["noise"])
            values = [r for r in values if r[metric] is not None]
            if values:
                ax.plot([100*r["noise"] for r in values], [100*r[metric] for r in values], "o-", label=method)
                rows.extend({**r, "noise_method": method} for r in values)
        ax.set(xlabel="Training label noise (%)", ylabel="Accuracy (%)", ylim=(0, 100), title="Label-noise sensitivity")
        ax.legend()
        ax.grid(alpha=.2)
        save_figure(fig, directory / "label_noise_curves")
        if rows:
            write_csv(directory / "label_noise_curve_data.csv", rows)
        sources["label_noise_curves"] = {"data": "label_noise_curve_data.csv"}
    previous = directory / "data_sources.json"
    all_sources = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else {}
    all_sources.update(sources)
    write_json(previous, all_sources)


if __name__ == "__main__":
    plot_comparisons()

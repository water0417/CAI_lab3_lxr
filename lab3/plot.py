"""Figures depend only on saved CSV/NPZ; no training or inference required."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

from .common import CLASSES, ROOT, write_csv, write_json
from .metrics import classification

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.dpi": 300, "svg.fonttype": "none"})


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_predictions(path, prefix):
    values = np.load(path)
    logits, labels = values["logits"].astype(np.float64), values["labels"]
    metrics = classification(logits, labels)
    cm = np.array(metrics["confusion_matrix"])
    fields = ["true_class", *CLASSES]
    write_csv(prefix.parent / (prefix.name + "_confusion.csv"),
              [{"true_class": name, **dict(zip(CLASSES, row.tolist()))} for name, row in zip(CLASSES, cm)], fields)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), constrained_layout=True)
    normalized = np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(1, keepdims=True)>0)
    for ax, matrix, title in zip(axes, [cm, normalized], ["Confusion matrix (count)", "Confusion matrix (row normalized)"]):
        im = ax.imshow(matrix, cmap="Blues", vmin=0)
        ax.set(xticks=np.arange(10), yticks=np.arange(10), xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel="Predicted class", ylabel="True class", title=title)
        plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, str(cm[i, j]) if matrix is cm else f"{matrix[i,j]:.2f}",
                        ha="center", va="center", fontsize=6,
                        color="white" if matrix[i, j] > matrix.max() * .55 else "black")
        fig.colorbar(im, ax=ax, fraction=.046)
    save_figure(fig, prefix.parent / (prefix.name + "_confusion"))
    for matrix, suffix, title in [(cm, "confusion_counts", "Confusion matrix (count)"),
                                  (normalized, "confusion_normalized", "Confusion matrix (row normalized)")]:
        fig, ax = plt.subplots(figsize=(6.8,6.1), constrained_layout=True)
        im=ax.imshow(matrix,cmap="Blues",vmin=0,vmax=max(1,int(cm.sum(1).max())) if matrix is cm else 1)
        ax.set(xticks=np.arange(10),yticks=np.arange(10),xticklabels=CLASSES,yticklabels=CLASSES,
               xlabel="Predicted class",ylabel="True class",title=title)
        plt.setp(ax.get_xticklabels(),rotation=50,ha="right",fontsize=9)
        plt.setp(ax.get_yticklabels(),fontsize=9)
        for i in range(10):
            for j in range(10):
                threshold=(cm.sum(1).max() if matrix is cm else 1)*.55
                ax.text(j,i,str(cm[i,j]) if matrix is cm else f"{matrix[i,j]:.2f}",ha="center",va="center",
                        fontsize=8,color="white" if matrix[i,j]>threshold else "black")
        fig.colorbar(im,ax=ax,fraction=.046)
        save_figure(fig,prefix.parent/(prefix.name+"_"+suffix))
    write_csv(prefix.parent / (prefix.name + "_per_class.csv"),
              [{"class": c, "accuracy": a, "support": int(s)} for c, a, s in
               zip(CLASSES, metrics["per_class_accuracy"], cm.sum(1))])
    fig,ax=plt.subplots(figsize=(7,4.4),constrained_layout=True)
    bars=ax.bar(np.arange(10),np.array(metrics["per_class_accuracy"])*100,color="#4477AA")
    ax.set(xticks=np.arange(10),xticklabels=CLASSES,ylabel="Per-class accuracy / recall (%)",ylim=(0,106),
           title=f"Per-class accuracy (overall={100*metrics['accuracy']:.2f}%)")
    plt.setp(ax.get_xticklabels(),rotation=45,ha="right",fontsize=9)
    ax.bar_label(bars,labels=[f"{100*a:.1f}" for a in metrics["per_class_accuracy"]],padding=2,fontsize=8)
    ax.grid(axis="y",alpha=.2)
    save_figure(fig,prefix.parent/(prefix.name+"_per_class_accuracy"))
    probs = softmax(logits, axis=1)
    predictions, confidence = probs.argmax(1), probs.max(1)
    correct = predictions == labels
    ordered = np.argsort(-confidence, kind="stable")
    coverage = np.arange(1, len(labels) + 1) / len(labels)
    risk = 1 - np.cumsum(correct[ordered]) / np.arange(1, len(labels) + 1)
    write_csv(prefix.parent / (prefix.name + "_risk_coverage.csv"),
              ({"coverage": float(c), "risk": float(r), "source_index": int(values["source_indices"][i]),
                "confidence": float(confidence[i])} for c, r, i in zip(coverage, risk, ordered)))
    write_csv(prefix.parent / (prefix.name + "_reliability.csv"), metrics["reliability"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    bins = metrics["reliability"]
    valid = [b for b in bins if b["count"]]
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    axes[0].plot([b["confidence"] for b in valid], [b["accuracy"] for b in valid], "o-", label=f"ECE={metrics['ece']:.3f}")
    axes[0].set(xlabel="Mean confidence", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1), title="Reliability diagram")
    axes[0].legend()
    axes[1].plot(coverage, risk)
    axes[1].set(xlabel="Coverage", ylabel="Selective risk", title=f"Risk-coverage (AURC={metrics['aurc']:.3f})")
    save_figure(fig, prefix.parent / (prefix.name + "_reliability_risk"))
    write_csv(prefix.parent / (prefix.name + "_predictions.csv"),
              ({"source_index": int(i), "true_label": int(y), "predicted_label": int(p),
                "confidence": float(c), "correct": int(p == y)}
               for i, y, p, c in zip(values["source_indices"], labels, predictions, confidence)))


def plot_run(path):
    path = Path(path)
    figure_dir = path / "figures"
    figure_dir.mkdir(exist_ok=True)
    sources = {}
    if (path / "history.csv").exists():
        with (path / "history.csv").open(encoding="utf-8-sig") as f:
            history = list(csv.DictReader(f))
        epochs = [int(r["epoch"]) for r in history]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        axes[0].plot(epochs, [float(r["train_loss"]) for r in history], label="Training objective")
        axes[0].plot(epochs, [float(r["validation_loss"]) for r in history], label="Validation NLL")
        axes[0].set(xlabel="Epoch", ylabel="Loss", title="Loss curves")
        axes[1].plot(epochs, [float(r["train_accuracy"]) for r in history], label="Training target accuracy")
        axes[1].plot(epochs, [float(r["validation_accuracy"]) for r in history], label="Validation accuracy")
        if any(r.get("ema_validation_accuracy") for r in history):
            axes[1].plot(epochs, [float(r["ema_validation_accuracy"]) for r in history], label="EMA validation accuracy")
        axes[1].set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1), title="Accuracy curves")
        for ax in axes:
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        save_figure(fig, figure_dir / "training_curves")
        sources["training_curves"] = {"input": "../history.csv", "note": "Training objective may differ from validation NLL; mixed-label training accuracy is target mass."}
    for split in ["validation", "test", "test_tta", "test_calibrated"]:
        predictions = path / f"{split}_predictions.npz"
        if predictions.exists():
            plot_predictions(predictions, figure_dir / split)
            sources[split] = {"input": f"../{predictions.name}", "fields": ["logits", "labels", "source_indices"]}
    write_json(figure_dir / "data_sources.json", sources)


def replot_explanation(directory):
    """Redraw one explanation collection from saved arrays."""
    directory=Path(directory)
    source = directory / "gradcam_data.npz"
    if source.exists():
        data = np.load(source)
        images, heats, ids = data["images"], data["heatmaps"], data["source_indices"]
        labels, predicted = data["labels"], data["predicted_labels"]
        with (directory / "sample_manifest.csv").open(encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
        nrows = max(1, int(np.ceil(len(ids) / 4)))
        for overlay, name in [(True, "gradcam_examples"), (False, "correct_and_error_examples")]:
            fig, axes = plt.subplots(nrows, 4, figsize=(12, 3 * nrows), squeeze=False, constrained_layout=True)
            for i, ax in enumerate(axes.flat):
                ax.axis("off")
                if i >= len(ids):
                    continue
                ax.imshow(images[i], interpolation="nearest")
                if overlay:
                    ax.imshow(heats[i], cmap="jet", alpha=.4, vmin=0, vmax=1)
                ax.set_title(f"ID {ids[i]}: true={CLASSES[labels[i]]}\npred={CLASSES[predicted[i]]} p={float(records[i]['confidence']):.2f}", fontsize=9)
            save_figure(fig, directory / name)
        fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
        for i, ax in enumerate(axes.flat):
            ax.imshow(data["featuremaps"][0, i], cmap="viridis")
            ax.set_title(f"Channel {i}")
            ax.axis("off")
        save_figure(fig, directory / "featuremaps_example")
def replot_auxiliary(path):
    """Redraw expensive-analysis figures from persisted arrays, without a model."""
    path=Path(path)
    for name in ["explanations","matched_explanations"]:
        replot_explanation(path/name)
    directory = path / "robustness"
    if (directory / "robustness.csv").exists():
        with (directory / "robustness.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        clean = next(row for row in rows if row["corruption"] == "clean")
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        for kind in sorted({row["corruption"] for row in rows} - {"clean"}):
            selected = [clean] + [row for row in rows if row["corruption"] == kind]
            ax.plot([int(row["severity"]) for row in selected], [float(row["accuracy"]) for row in selected], "o-", label=kind)
        ax.set(xlabel="Severity level (specific to each corruption)", ylabel="Accuracy", ylim=(0, 1), title="Corruption robustness")
        ax.legend()
        ax.grid(alpha=.2)
        save_figure(fig, directory / "robustness_curves")
        if (directory / "corruption_examples.npz").exists():
            data = np.load(directory / "corruption_examples.npz")
            images, names = data["images"], data["names"]
            fig, axes = plt.subplots(len(names), images.shape[1], figsize=(12, 2 * len(names)), squeeze=False, constrained_layout=True)
            for i in range(len(names)):
                for j in range(images.shape[1]):
                    axes[i, j].imshow(images[i, j], interpolation="nearest")
                    axes[i, j].axis("off")
                    axes[i, j].set_title(f"{names[i]} / ID {j}", fontsize=8)
            save_figure(fig, directory / "corruption_examples")


def replot_data_figures():
    directory = ROOT / "results" / "data_figures"
    source = directory / "sample_grid_data.npz"
    if not source.exists():
        return
    with np.load(source) as data:
        images, labels, indices = data["images"], data["labels"], data["source_indices"]
    fig, axes = plt.subplots(10, 6, figsize=(9, 13), constrained_layout=True)
    for ax, image, label, ix in zip(axes.flat, images, labels, indices):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(f"{CLASSES[label]} / {ix}", fontsize=8)
        ax.axis("off")
    save_figure(fig, directory / "training_samples")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="Run ID, or all")
    args = parser.parse_args()
    for path in sorted((ROOT / "runs").glob("*")) if args.run == "all" else [ROOT / "runs" / args.run]:
        if path.is_dir():
            plot_run(path)


if __name__ == "__main__":
    main()

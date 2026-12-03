"""Post-freeze image explanations and deterministic corruption experiments."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.nn import functional as F

from .common import CLASSES, ROOT, write_csv, write_json
from .data import BatchTransform, CIFARSubset, load_datasets, loaders
from .metrics import classification
from .models import cam_layer
from .plot import save_figure
from .train import predict, save_predictions


def explanations(identifier, sample_indices=None, output_directory="explanations"):
    from .evaluate import load_run
    path, config, model, device = load_run(identifier)
    source = np.load(path / "test_predictions.npz")
    logits, labels, indices = source["logits"], source["labels"], source["source_indices"]
    probabilities = softmax(np.asarray(logits,dtype=np.float64),axis=1)
    predicted, confidence = probabilities.argmax(1), probabilities.max(1)
    correct = np.flatnonzero(predicted == labels)
    wrong = np.flatnonzero(predicted != labels)
    # Deterministic illustrations: early correct samples, most confident wrong samples.
    selected = np.concatenate([correct[:6], wrong[np.argsort(-confidence[wrong], kind="stable")][:6]])
    if sample_indices is not None:
        positions={int(value):i for i,value in enumerate(indices)}
        selected=np.array([positions[int(value)] for value in sample_indices],dtype=np.int64)
    with np.load(ROOT / "data" / "cifar10.npz") as data:
        images = data["test_images"][indices[selected]]
    directory = path / output_directory
    directory.mkdir(exist_ok=True)
    transform = BatchTransform(config, device)
    activations, gradients = {}, {}

    def hook(_module, _inputs, output):
        activations["value"] = output.detach().clone()
        if output.requires_grad:
            output.register_hook(lambda grad: gradients.update(value=grad.detach().clone()))

    handle = cam_layer(model).register_forward_hook(hook)
    heatmaps, featuremaps, pooled_gradients, full_gradients, pre_relu_cams, rows = [], [], [], [], [], []
    for position, image in zip(selected, images):
        x = transform(torch.tensor(image.transpose(2, 0, 1)[None, ...])).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        score = model(x)
        target = int(predicted[position])
        score[0, target].backward()
        weights = gradients["value"].mean((2, 3), keepdim=True)
        pre_relu=(weights * activations["value"]).sum(1,keepdim=True)
        raw = pre_relu.relu()
        raw = F.interpolate(raw, (32, 32), mode="bilinear", align_corners=False)[0, 0]
        raw = raw / raw.max().clamp_min(1e-12)
        heatmaps.append(raw.cpu().numpy())
        featuremaps.append(activations["value"][0].cpu().numpy())
        pooled_gradients.append(weights[0,:,0,0].cpu().numpy())
        full_gradients.append(gradients["value"][0].cpu().numpy())
        pre_relu_cams.append(pre_relu[0,0].detach().cpu().numpy())
        rows.append({"source_index": int(indices[position]), "true_label": int(labels[position]),
                     "predicted_label": target, "confidence": float(confidence[position]),
                     "correct": int(target == labels[position]), "target_for_cam": target})
    handle.remove()
    np.savez_compressed(directory / "gradcam_data.npz", images=images, heatmaps=np.array(heatmaps),
                        featuremaps=np.array(featuremaps), pooled_gradient_weights=np.array(pooled_gradients),
                        raw_feature_gradients=np.array(full_gradients),pre_relu_cams=np.array(pre_relu_cams),
                        source_indices=indices[selected],
                        labels=labels[selected], predicted_labels=predicted[selected])
    write_csv(directory / "sample_manifest.csv", rows)
    nrows = max(1, int(np.ceil(len(selected) / 4)))
    fig, axes = plt.subplots(nrows, 4, figsize=(12, 3 * nrows), squeeze=False, constrained_layout=True)
    for ax, row, image, heat in zip(axes.flat, rows, images, heatmaps):
        ax.imshow(image, interpolation="nearest")
        ax.imshow(heat, cmap="jet", alpha=.4, vmin=0, vmax=1)
        ax.set_title(f"ID {row['source_index']}: true={CLASSES[row['true_label']]}\npred={CLASSES[row['predicted_label']]} ({row['confidence']:.2f})", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    save_figure(fig, directory / "gradcam_examples")
    if featuremaps:
        fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
        for ix, ax in enumerate(axes.flat):
            ax.imshow(featuremaps[0][ix], cmap="viridis")
            ax.set_title(f"Channel {ix}")
            ax.axis("off")
        save_figure(fig, directory / "featuremaps_example")
    # Plain images for error inspection, independently of the heatmap overlay.
    fig, axes = plt.subplots(nrows, 4, figsize=(12, 3 * nrows), squeeze=False, constrained_layout=True)
    for ax, row, image in zip(axes.flat, rows, images):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(f"ID {row['source_index']}: {CLASSES[row['true_label']]}\n{CLASSES[row['predicted_label']]} p={row['confidence']:.2f}", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    save_figure(fig, directory / "correct_and_error_examples")
    write_json(directory / "data_sources.json", {"data": "gradcam_data.npz", "indices": "sample_manifest.csv",
               "selection": ("matched to the final model's deterministic illustration indices" if sample_indices is not None else "first six correct, six most confident wrong; display examples, not random error-rate estimate"),
               "cam_target": "predicted class", "layer": str(cam_layer(model).__class__.__name__),
               "gradient_precision":"FP32; target class is the saved evaluation prediction",
               "saved_arrays":"all activation channels, full feature gradients, spatially pooled gradient weights, pre-ReLU CAMs, normalized resized heatmaps",
               "scope": "qualitative explanation; no causal claim"})


def corrupt(images, kind, strength, seed):
    if kind == "gaussian_noise":
        rng = np.random.default_rng(seed)
        # Same underlying noise draw across severity, scaled deterministically.
        return np.clip(images.astype(np.float32) / 255 + rng.normal(0, strength, images.shape), 0, 1).__mul__(255).astype(np.uint8)
    if kind == "blur":
        return np.stack([np.array(Image.fromarray(im).filter(ImageFilter.GaussianBlur(strength))) for im in images])
    enhancer = ImageEnhance.Brightness if kind == "brightness" else ImageEnhance.Contrast
    return np.stack([np.array(enhancer(Image.fromarray(im)).enhance(strength)) for im in images])


def corruption_experiment(identifier, protocol):
    from .evaluate import load_run
    path, config, model, device = load_run(identifier)
    directory = path / "robustness"
    directory.mkdir(exist_ok=True)
    with np.load(ROOT / "data" / "cifar10.npz") as data:
        images, labels = data["test_images"], data["test_labels"]
    transform = BatchTransform(config, device)
    rows = []
    clean = json.loads((path / "test_metrics.json").read_text(encoding="utf-8"))
    rows.append({"corruption": "clean", "severity": 0, "strength": 0., "accuracy": clean["accuracy"],
                 "macro_f1": clean["macro_f1"], "ece": clean["ece"], "nll": clean["nll"]})
    examples = [images[:6]]
    example_names = ["clean"]
    for kind, strengths in protocol["corruptions"].items():
        for severity, strength in enumerate(strengths, 1):
            values = corrupt(images, kind, strength, protocol["corruption_seed"])
            dataset = CIFARSubset(values, labels, np.arange(len(labels)))
            loader = loaders({"test": dataset}, config)["test"]
            logits, y, ids = predict(model, loader, transform, config, device)
            name = f"{kind}_s{severity}"
            save_predictions(directory / f"{name}_predictions.npz", logits, y, ids)
            metrics = classification(logits, y)
            write_json(directory / f"{name}_metrics.json", metrics)
            rows.append({"corruption": kind, "severity": severity, "strength": strength,
                         **{key: metrics[key] for key in ["accuracy", "macro_f1", "ece", "nll"]}})
            if severity == len(strengths):
                examples.append(values[:6])
                example_names.append(name)
    write_csv(directory / "robustness.csv", rows)
    np.savez_compressed(directory / "corruption_examples.npz", images=np.array(examples), names=example_names,
                        source_indices=np.arange(6))
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for kind in protocol["corruptions"]:
        selected = [rows[0]] + [row for row in rows if row["corruption"] == kind]
        ax.plot([r["severity"] for r in selected], [r["accuracy"] for r in selected], "o-", label=kind)
    ax.set(xlabel="Severity level (specific to each corruption)", ylabel="Accuracy", ylim=(0, 1), title="Corruption robustness")
    ax.legend()
    ax.grid(alpha=.2)
    save_figure(fig, directory / "robustness_curves")
    write_json(directory / "data_sources.json", {"figure": "robustness_curves", "data": "robustness.csv",
               "raw_predictions": "*_predictions.npz", "examples": "corruption_examples.npz",
               "corruptions": protocol["corruptions"], "seed": protocol["corruption_seed"],
               "note": "Custom deterministic corruptions; do not claim this is CIFAR-10-C."})


def explain_and_corrupt(protocol):
    for identifier in sorted(set(protocol["robustness_models"] + ["I_student_kd"])):
        explanations(identifier)
    with np.load(ROOT/"runs"/protocol["final_run"]/"explanations/gradcam_data.npz") as source:
        matched_indices=source["source_indices"].copy()
    for identifier in sorted(set(["F00_baseline","I_student_kd"])-{protocol["final_run"]}):
        explanations(identifier,matched_indices,"matched_explanations")
    for identifier in sorted(set(protocol["robustness_models"])):
        corruption_experiment(identifier, protocol)

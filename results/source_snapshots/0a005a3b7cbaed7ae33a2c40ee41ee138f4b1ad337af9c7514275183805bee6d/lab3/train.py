"""Train one immutable experiment, save restart state, update report after completion."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import ROOT, environment, seed_everything, sha256, source_manifest, write_csv, write_json
from .data import BatchTransform, load_datasets, loaders, mixed_batch
from .metrics import classification
from .models import build_model


def autocast_context(config, device):
    if not config.get("amp", False):
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)


def make_grad_scaler(enabled):
    """Use the same CUDA GradScaler algorithm across PyTorch 2.1+ APIs."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def loss_function(logits, targets, config, class_weights=None):
    smoothing = config.get("smoothing", .1) if config.get("loss", "ce") == "smooth" else 0.
    targets = targets * (1 - smoothing) + smoothing / targets.shape[1]
    logp = F.log_softmax(logits.float(), 1)
    terms = -targets * logp
    if config.get("loss") == "focal":
        terms *= (1 - logp.exp()).pow(config.get("focal_gamma", 2.))
    if class_weights is not None:
        terms *= class_weights[None, :]
    return terms.sum(1).mean()


@torch.inference_mode()
def predict(model, loader, transform, config, device, tta=False):
    model.eval()
    output, labels, indices = [], [], []
    for x, y, ids in loader:
        x = transform(x)
        with autocast_context(config, device):
            logits = model(x).float()
            if tta:
                # Return log of averaged probabilities, not averaged logits.
                p = (logits.softmax(1) + model(x.flip(-1)).float().softmax(1)) / 2
                logits = p.clamp_min(1e-12).log()
        output.append(logits.cpu().numpy())
        labels.append(y.numpy())
        indices.append(ids.numpy())
    return np.concatenate(output), np.concatenate(labels), np.concatenate(indices)


def save_predictions(path, logits, labels, indices):
    np.savez_compressed(path, logits=logits, labels=labels, source_indices=indices)


def save_torch(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def load_checkpoint(path, device="cpu"):
    # Only use for checkpoints produced by this project / trusted local runs.
    return torch.load(path, map_location=device, weights_only=False)


def train(config, resume=False, stop_after_epoch=None):
    output = ROOT / "runs" / config["id"]
    output.mkdir(parents=True, exist_ok=True)
    config = deepcopy(config)
    config_path = output / "config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved != config:
            raise ValueError("Run ID already has a different config; choose a new ID")
        status_path = output / "status.json"
        if status_path.exists() and json.loads(status_path.read_text(encoding="utf-8"))["state"] == "completed":
            print(f"SKIP completed {config['id']}", flush=True)
            return output
        if not resume:
            raise ValueError("Existing incomplete run; pass --resume")
    write_json(config_path, config)
    source_path = output / "source_manifest.json"
    source = source_manifest()
    if source_path.exists():
        previous_source = json.loads(source_path.read_text(encoding="utf-8"))
        previous_hash = previous_source.get("training_sha256", previous_source["combined_sha256"])
        if previous_hash != source["training_sha256"]:
            raise ValueError("Training code changed since this incomplete run; use a new run ID to avoid mixing versions")
    write_json(source_path, source)
    seed_everything(config["seed"], config.get("threads", 8))
    device_name = config.get("device", "auto")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Formal GPU configuration requires CUDA; refusing silent CPU fallback")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else
                          "cpu" if device_name == "auto" else device_name)
    metadata = json.loads((ROOT / "data" / "metadata.json").read_text(encoding="utf-8"))
    dataset_hash = sha256(ROOT / "data" / "cifar10.npz") if (ROOT / "data" / "cifar10.npz").exists() else None
    if metadata.get("dataset_sha256") and metadata["dataset_sha256"] != dataset_hash:
        raise ValueError("Prepared dataset content changed; refusing to mix data versions")
    write_json(output / "environment.json", {**environment(), "device": str(device),
               "split_sha256": sha256(ROOT / "data" / "splits.npz"), "config_sha256": sha256(config_path),
               "source_sha256": source["combined_sha256"], "dataset_sha256": dataset_hash,
               "concurrent_cuda_jobs_limit": int(os.environ.get("LAB3_CONCURRENT_JOBS", "1")),
               "shared_gpu_training": os.environ.get("LAB3_PARALLEL", "0") == "1"})
    sets = load_datasets(config, output)
    batch_loaders = loaders({k: v for k, v in sets.items() if k in ["train", "validation"]}, config)
    transform = BatchTransform(config, device)
    model = build_model(config).to(device)
    if config.get("pretrained"):
        from torchvision.models import ResNet18_Weights, MobileNet_V3_Small_Weights
        weights_enum = ResNet18_Weights.DEFAULT if config["model"] == "resnet18" else MobileNet_V3_Small_Weights.DEFAULT
        cached = Path(torch.hub.get_dir()) / "checkpoints" / weights_enum.url.rsplit("/", 1)[-1]
        write_json(output / "pretrained_weights.json", {"enum": str(weights_enum), "url": weights_enum.url,
                   "cached_filename": cached.name, "sha256": sha256(cached) if cached.exists() else None,
                   "external_training_data": "ImageNet-1K"})
    structure = []
    handles = []
    for name, module in model.named_modules():
        if name and not any(module.children()):
            def capture(current, _inputs, output_tensor, layer_name=name):
                if torch.is_tensor(output_tensor):
                    structure.append({"layer": layer_name, "type": type(current).__name__,
                                      "output_shape": str(list(output_tensor.shape)),
                                      "parameters": sum(p.numel() for p in current.parameters(recurse=False))})
            handles.append(module.register_forward_hook(capture))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(2, 3, config.get("image_size", 32), config.get("image_size", 32), device=device))
    for handle in handles:
        handle.remove()
    write_csv(output / "model_structure.csv", structure)
    parameters = sum(p.numel() for p in model.parameters())
    head_name = "fc" if hasattr(model, "fc") else "classifier"
    head = [p for n, p in model.named_parameters() if n.startswith(head_name)]
    body = [p for n, p in model.named_parameters() if not n.startswith(head_name)]
    ratio = config.get("backbone_lr_ratio", .1 if config.get("pretrained") else 1.)
    groups = [{"params": body, "lr": config["lr"] * ratio}, {"params": head, "lr": config["lr"]}]
    optimizer = torch.optim.SGD(groups, momentum=.9, weight_decay=config.get("weight_decay", 5e-4), nesterov=True)

    def schedule(epoch):
        warm = config.get("warmup", 0)
        if epoch < warm:
            return (epoch + 1) / warm
        if config.get("scheduler", "cosine") in ["constant", "time_cosine"]:
            return 1.
        t = (epoch - warm) / max(1, config["epochs"] - warm)
        return .01 + .99 * .5 * (1 + np.cos(np.pi * min(1., t)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = make_grad_scaler(config.get("amp", False) and device.type == "cuda")
    ema = deepcopy(model).eval().requires_grad_(False) if config.get("ema", False) else None
    teacher = None
    if config.get("teacher"):
        checkpoint = load_checkpoint(ROOT / "runs" / config["teacher"] / "checkpoints" / "best.pt", device)
        teacher_config = {**checkpoint["config"], "pretrained": False}
        teacher = build_model(teacher_config).to(device)
        teacher.load_state_dict(checkpoint["model"])
        teacher.eval().requires_grad_(False)
        if teacher_config.get("image_size", 32) != config.get("image_size", 32):
            raise ValueError("Teacher/student input size must match for this protocol")
    weights = None
    if config.get("class_weighted"):
        counts = torch.bincount(sets["train"].labels, minlength=10).to(device).float()
        weights = (counts.sum() / (10 * counts)).clamp_max(100)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    epoch_start, best, bad_epochs, history, elapsed_before = 0, -1., 0, [], 0.
    if resume and (checkpoints / "last.pt").exists():
        checkpoint = load_checkpoint(checkpoints / "last.pt", device)
        if checkpoint["config"] != config:
            raise ValueError("Checkpoint config mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        if ema is not None:
            ema.load_state_dict(checkpoint["ema"])
        best, bad_epochs = checkpoint["best"], checkpoint["bad_epochs"]
        epoch_start, history = checkpoint["epoch"] + 1, checkpoint["history"]
        elapsed_before = checkpoint["elapsed_seconds"]
        restore_rng(checkpoint["rng"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    write_json(output / "status.json", {"state": "running", "next_epoch": epoch_start + 1,
               "purpose": config.get("purpose", "formal"), "test_evaluated": False})
    started = time.perf_counter()
    reason = "epoch_budget"
    for epoch in range(epoch_start, config["epochs"]):
        batch_loaders["train"].sampler.generator.manual_seed(config["seed"] + 1009 * epoch)
        epoch_time = time.perf_counter()
        model.train()
        frozen = epoch < config.get("head_epochs", 0)
        for p in body:
            p.requires_grad_(not frozen)
        if frozen:
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        total_loss, total_score, seen = 0., 0., 0
        train_started = time.perf_counter()
        for batch, labels, _ in batch_loaders["train"]:
            if config.get("scheduler") == "time_cosine":
                progress = min(1., (elapsed_before + time.perf_counter() - started) / config["max_seconds"])
                warm_fraction = config.get("time_warmup_fraction", .02)
                multiplier = (max(.01, progress / warm_fraction) if progress < warm_fraction else
                              .01 + .99 * .5 * (1 + np.cos(np.pi * (progress - warm_fraction) / (1 - warm_fraction))))
                optimizer.param_groups[0]["lr"] = config["lr"] * ratio * multiplier
                optimizer.param_groups[1]["lr"] = config["lr"] * multiplier
            labels = labels.to(device, non_blocking=True)
            x, targets = mixed_batch(transform(batch, training=True), labels, config)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(config, device):
                logits = model(x)
                loss = loss_function(logits, targets, config, weights)
                if teacher is not None:
                    temperature = config.get("distill_temperature", 4.)
                    alpha = config.get("distill_alpha", .5)
                    with torch.no_grad():
                        teacher_logits = teacher(x).float()
                    distill = F.kl_div(F.log_softmax(logits.float() / temperature, 1),
                                      F.softmax(teacher_logits / temperature, 1), reduction="batchmean") * temperature ** 2
                    loss = (1 - alpha) * loss + alpha * distill
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {config['id']} epoch {epoch+1}")
            scaler.scale(loss).backward()
            if config.get("gradient_clip"):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                decay = config.get("ema_decay", .999)
                # includes BN buffers; integer counters must be copied, never averaged.
                with torch.no_grad():
                    source_state = model.state_dict()
                    for key, destination in ema.state_dict().items():
                        source = source_state[key]
                        if destination.is_floating_point():
                            destination.lerp_(source, 1 - decay)
                        else:
                            destination.copy_(source)
            total_loss += float(loss.detach()) * len(labels)
            # Equals ordinary accuracy for hard labels, mixed-target expected accuracy otherwise.
            total_score += float(targets.gather(1, logits.argmax(1, keepdim=True)).sum())
            seen += len(labels)
            if config.get("max_seconds") and elapsed_before + time.perf_counter() - started >= config["max_seconds"]:
                break
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - train_started
        logits, y, ids = predict(model, batch_loaders["validation"], transform, config, device)
        metrics = classification(logits, y)
        selected_model, variant, selected_logits, selected_metrics = model, "raw", logits, metrics
        ema_accuracy = None
        if ema is not None:
            ema_logits, _, _ = predict(ema, batch_loaders["validation"], transform, config, device)
            ema_metrics = classification(ema_logits, y)
            ema_accuracy = ema_metrics["accuracy"]
            if ema_accuracy > metrics["accuracy"]:
                selected_model, variant, selected_logits, selected_metrics = ema, "ema", ema_logits, ema_metrics
        accuracy = selected_metrics["accuracy"]
        improved = accuracy > best
        if improved:
            best, bad_epochs = accuracy, 0
            save_torch(checkpoints / "best.pt", {"model": selected_model.state_dict(), "config": config,
                       "epoch": epoch, "variant": variant, "validation_accuracy": accuracy})
            save_predictions(output / "validation_predictions.npz", selected_logits, y, ids)
            write_json(output / "validation_metrics.json", selected_metrics)
        else:
            bad_epochs += 1
        row = {"epoch": epoch + 1, "train_loss": total_loss / seen, "train_accuracy": total_score / seen,
               "validation_loss": metrics["nll"], "validation_accuracy": metrics["accuracy"],
               "ema_validation_accuracy": ema_accuracy, "selected_validation_accuracy": accuracy,
               "lr_backbone": optimizer.param_groups[0]["lr"], "lr_head": optimizer.param_groups[1]["lr"],
               "train_seconds": train_seconds, "train_images_per_second": seen / train_seconds,
               "epoch_seconds": time.perf_counter() - epoch_time,
               "cumulative_seconds": elapsed_before + time.perf_counter() - started,
               "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
        history.append(row)
        scheduler.step()
        write_csv(output / "history.csv", history)
        save_torch(checkpoints / "last.pt", {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "ema": ema.state_dict() if ema is not None else None,
            "rng": rng_state(), "epoch": epoch, "config": config, "best": best,
            "bad_epochs": bad_epochs, "history": history, "elapsed_seconds": row["cumulative_seconds"]})
        write_json(output / "status.json", {"state": "running", "completed_epochs": epoch + 1,
                   "best_validation_accuracy": best, "test_evaluated": False})
        print(f"{config['id']} epoch={epoch+1}/{config['epochs']} loss={row['train_loss']:.4f} "
              f"val={accuracy:.4f} best={best:.4f} epoch_s={row['epoch_seconds']:.1f}", flush=True)
        # Used for restart verification / explicit controlled interruption, not early stopping.
        if stop_after_epoch and epoch + 1 >= stop_after_epoch:
            return output
        if config.get("patience", 0) and bad_epochs >= config["patience"]:
            reason = "early_stopping"
            break
        if config.get("max_seconds") and row["cumulative_seconds"] >= config["max_seconds"]:
            reason = "wall_clock_budget"
            break
    checkpoint = load_checkpoint(checkpoints / "best.pt", device)
    model.load_state_dict(checkpoint["model"])
    logits, y, ids = predict(model, batch_loaders["validation"], transform, config, device)
    save_predictions(output / "validation_predictions.npz", logits, y, ids)
    metrics = classification(logits, y)
    write_json(output / "validation_metrics.json", metrics)
    write_json(output / "summary.json", {"id": config["id"], "purpose": config.get("purpose", "formal"),
               "completed_epochs": len(history), "best_epoch": checkpoint["epoch"] + 1,
               "best_variant": checkpoint["variant"], "parameters": parameters,
               "checkpoint_bytes": (checkpoints / "best.pt").stat().st_size,
               "training_samples": len(sets["train"]), "validation": metrics,
               "elapsed_seconds": history[-1]["cumulative_seconds"], "stop_reason": reason,
               "train_accuracy_definition": "Expected target mass on predicted class; soft targets for Mixup/CutMix",
               "test_evaluated": False})
    write_json(output / "status.json", {"state": "trained_pending_artifacts", "completed_epochs": len(history),
               "purpose": config.get("purpose", "formal"), "test_evaluated": False})
    from .plot import plot_run
    plot_run(output)
    if config.get("purpose") in ["formal", "screening"] and os.environ.get("LAB3_PARALLEL", "0") != "1":
        from .compare import plot_comparisons
        plot_comparisons([config["group"]])
    write_json(output / "status.json", {"state": "completed", "completed_epochs": len(history),
               "purpose": config.get("purpose", "formal"), "test_evaluated": False})
    from .report import refresh
    refresh()
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(json.loads(args.config.read_text(encoding="utf-8")), args.resume)


if __name__ == "__main__":
    main()

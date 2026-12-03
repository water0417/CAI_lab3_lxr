"""Create the complete planned matrix; adaptive stages are materialized later."""
from __future__ import annotations

from copy import deepcopy
import json

from .common import ROOT, write_csv, write_json

BASE = {"model": "resnet18", "stem": "cifar3", "pretrained": False,
        "attention": "none", "image_size": 32, "epochs": 60, "batch_size": 128,
        "lr": .1, "weight_decay": 5e-4, "scheduler": "cosine", "warmup": 0,
        "augmentation": "basic", "loss": "ce", "ema": False, "amp": True,
        "seed": 42, "data_seed": 20261201, "workers": 4, "threads": 8,
        "device": "cuda", "purpose": "formal", "patience": 0}


def create_plan():
    experiments = []

    def add(identifier, group, section, comparison=None, **overrides):
        config = {**deepcopy(BASE), **overrides, "id": identifier, "group": group,
                  "report_section": section, "comparison": comparison}
        experiments.append(config)

    add("A01_cnn", "architecture", "4.1.3 ", model="cnn")
    add("A02_resnet", "architecture", "4.2.4 ", comparison="A01_cnn")
    add("A03_mobile", "architecture", "4.2.4 ", comparison="A02_resnet", model="mobilenet")
    # Matched initialization comparisons: identical stem, size, head schedule, and LRs.
    for size in [32, 96]:
        add(f"A04_transfer_scratch_{size}", "transfer", "4.2.4 ", stem="transfer7", image_size=size,
            lr=.01, backbone_lr_ratio=.1, head_epochs=5)
        add(f"A05_transfer_pretrained_{size}", "transfer", "4.2.4 ",
            comparison=f"A04_transfer_scratch_{size}", stem="transfer7", pretrained=True,
            image_size=size, lr=.01, backbone_lr_ratio=.1, head_epochs=5)
    add("A06_mobile_transfer_scratch", "transfer", "4.2.4 ", model="mobilenet", lr=.01,
        backbone_lr_ratio=.1, head_epochs=5)
    add("A07_mobile_pretrained", "transfer", "4.2.4 ", comparison="A06_mobile_transfer_scratch",
        model="mobilenet", pretrained=True, lr=.01, backbone_lr_ratio=.1, head_epochs=5)
    for attention in ["se", "cbam"]:
        add(f"B_{attention}", "attention", "4.3.3 ", comparison="A02_resnet", attention=attention)
    for augmentation in ["none", "basic_erasing", "basic_randaugment", "basic_mixup", "basic_cutmix"]:
        add(f"C_{augmentation}", "augmentation", "4.4.5 ", comparison="A02_resnet", augmentation=augmentation)
    add("C_randaugment_m5", "augmentation_strength", "4.4.5 ", comparison="C_basic_randaugment",
        augmentation="basic_randaugment", rand_magnitude=5)
    add("C_mixup_alpha04", "augmentation_strength", "4.4.5 ", comparison="C_basic_mixup",
        augmentation="basic_mixup", mix_alpha=.4)
    for loss in ["smooth", "focal"]:
        add(f"D_{loss}", "loss", "4.5.3 ", comparison="A02_resnet", loss=loss)
    add("E_constant", "schedule", "4.6.6 ", comparison="A02_resnet", scheduler="constant")
    add("E_warmup", "schedule", "4.6.6 ", comparison="A02_resnet", warmup=5)
    add("E_earlystop", "earlystop", "4.6.6 ", comparison="A02_resnet", patience=15)
    add("E_ema", "ema", "4.6.6 ", comparison="A02_resnet", ema=True)
    add("E_fp32", "precision", "4.6.6 ", comparison="A02_resnet", amp=False)
    # Four-way interaction reuses CE/basic, CE/CutMix and smoothing/basic runs.
    add("F_cutmix_smooth", "interaction", "4.7.3 ", comparison="C_basic_cutmix",
        augmentation="basic_cutmix", loss="smooth")
    for fraction in [.1, .25, .5]:
        suffix = str(int(fraction * 100))
        add(f"J_data_scratch_{suffix}", "data_efficiency", "4.13.1 ", fraction=fraction,
            stem="transfer7", lr=.01, backbone_lr_ratio=.1, head_epochs=5)
        add(f"J_data_pretrained_{suffix}", "data_efficiency", "4.13.2 ",
            comparison=f"J_data_scratch_{suffix}", fraction=fraction, pretrained=True,
            stem="transfer7", lr=.01, backbone_lr_ratio=.1, head_epochs=5)
        add(f"J_data_aug_{suffix}", "data_efficiency", "4.13.2 ",
            comparison=f"J_data_scratch_{suffix}", fraction=fraction, stem="transfer7",
            lr=.01, backbone_lr_ratio=.1, head_epochs=5, augmentation="basic_cutmix")
    add("J_data_aug_100", "data_efficiency", "4.13.2 ", comparison="A04_transfer_scratch_32",
        stem="transfer7", lr=.01, backbone_lr_ratio=.1, head_epochs=5, augmentation="basic_cutmix")
    for loss in ["ce", "focal"]:
        add(f"K_longtail_{loss}", "longtail", "4.13.3 ", imbalance=50., loss=loss,
            comparison="K_longtail_ce" if loss != "ce" else None)
    add("K_longtail_weighted", "longtail", "4.13.3 ", comparison="K_longtail_ce",
        imbalance=50., class_weighted=True)
    for noise in [.1, .2]:
        for method in ["ce", "smooth", "cutmix", "earlystop"]:
            add(f"L_noise{int(noise*100)}_{method}", "label_noise", "4.13.4 ", noise=noise,
                loss="smooth" if method == "smooth" else "ce",
                augmentation="basic_cutmix" if method == "cutmix" else "basic",
                patience=15 if method == "earlystop" else 0,
                comparison=f"L_noise{int(noise*100)}_ce" if method != "ce" else None)
    for lr in [.03, .1]:
        for decay in [1e-4, 5e-4]:
            add(f"H_search_lr{lr}_wd{decay}", "hpo", "4.6.5 ", lr=lr, weight_decay=decay, epochs=20,
                purpose="screening")
    for config in experiments:
        path = ROOT / "configs" / "screen" / (config["id"] + ".json")
        write_json(path, config)
    pilot = {**BASE, "id": "P00_cpu_pipeline", "model": "cnn", "epochs": 2, "fraction": .01,
             "batch_size": 32, "workers": 0, "threads": 4, "device": "cpu", "amp": False,
             "purpose": "pilot", "group": "pipeline", "report_section": "4.14.5 "}
    write_json(ROOT / "configs" / "pilot.json", pilot)
    adaptive = [
        {"stage": "confirm", "section": "4.7.1", "plan": "Validation-selected candidates; 180 epochs with selection seed42; independent confirmation seeds43/44/45"},
        {"stage": "ablation", "section": "4.7.2", "plan": "Remove attention, augmentation, loss change, EMA and schedule individually at matched budget"},
        {"stage": "distillation", "section": "4.8", "plan": "Teacher/student matched at selected teacher input size; MobileNet standalone vs KD; T=4 alpha=0.5"},
        {"stage": "wall_clock", "section": "4.14", "plan": "Baseline/final time budget fixed from GPU pilot before training"},
        {"stage": "freeze_test", "section": "4.9-4.12,4.15", "plan": "Frozen checkpoints: clean/TTA/ensemble/calibration/Grad-CAM/corruption/statistics"},
    ]
    write_json(ROOT / "configs" / "manifest.json", {"schema_version": 1, "screen_epochs": 60,
               "confirm_epochs": 180, "experiments": experiments, "adaptive_stages": adaptive,
               "selection_policy": "Only validation. Test selection prohibited. GPU pilot precedes budget lock."})
    write_csv(ROOT / "results" / "experiment_plan.csv", ({"id": c["id"], "group": c["group"],
              "report_section": c["report_section"].strip(), "purpose": c["purpose"], "epochs": c["epochs"],
              "comparison": c.get("comparison"), "config": f"configs/screen/{c['id']}.json"} for c in experiments))
    print(f"Created {len(experiments)} fixed configurations and {len(adaptive)} adaptive stages", flush=True)


if __name__ == "__main__":
    create_plan()

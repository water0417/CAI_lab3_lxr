"""Validation-only adaptive stages. Selection decisions are persisted before test."""
from __future__ import annotations

from copy import deepcopy
import csv
import json

from .common import ROOT, write_json
from .plan import BASE


def completed_configs():
    values = []
    for path in (ROOT / "runs").glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        if config.get("purpose") == "formal":
            values.append((config, summary))
    return values


def save_config(config, stage):
    path = ROOT / "configs" / stage / (config["id"] + ".json")
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Refusing to change existing adaptive config: {path}")
    write_json(path, config)
    return path


def select_combinations():
    if (ROOT / "results" / "freeze.json").exists():
        raise ValueError("Test protocol already frozen; selection is locked")
    values = completed_configs()
    lookup = {config["id"]: (config, summary) for config, summary in values}
    required = ["A02_resnet", "B_se", "B_cbam", "D_smooth", "D_focal", "E_ema", "E_warmup",
                "E_constant", "C_basic_erasing", "C_basic_randaugment", "C_basic_mixup", "C_basic_cutmix"]
    missing = [name for name in required if name not in lookup]
    if missing:
        raise ValueError(f"Complete single-factor experiments first: {missing}")

    def winner(ids):
        return max((lookup[i] for i in ids), key=lambda pair: pair[1]["validation"]["accuracy"])[0]

    baseline = lookup["A02_resnet"][0]
    eligible = [(c, s) for c, s in values if c.get("fraction", 1) == 1 and c.get("noise", 0) == 0
                and c.get("imbalance", 1) == 1 and c["epochs"] == baseline["epochs"]
                and c["group"] not in ["data_efficiency", "confirm", "ablation", "repeat", "distillation", "wall_clock"]]
    best_single = max(eligible, key=lambda pair: pair[1]["validation"]["accuracy"])[0]
    attention = winner(["A02_resnet", "B_se", "B_cbam"])
    augmentation = winner(["A02_resnet", "C_none", "C_basic_erasing", "C_basic_randaugment", "C_basic_mixup",
                           "C_basic_cutmix", "C_randaugment_m5", "C_mixup_alpha04"])
    loss = winner(["A02_resnet", "D_smooth", "D_focal"])
    schedule = winner(["A02_resnet", "E_warmup", "E_constant"])
    combo = {**deepcopy(baseline), "attention": attention.get("attention", "none"),
             "augmentation": augmentation["augmentation"], "loss": loss["loss"],
             "scheduler": schedule["scheduler"], "warmup": schedule.get("warmup", 0),
             "ema": lookup["E_ema"][1]["validation"]["accuracy"] > lookup["A02_resnet"][1]["validation"]["accuracy"]}
    for key in ["mix_alpha", "rand_magnitude"]:
        if key in augmentation:
            combo[key] = augmentation[key]
    search = []
    for path in (ROOT / "runs").glob("H_search*/summary.json"):
        c = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        s = json.loads(path.read_text(encoding="utf-8"))
        search.append((c, s))
    if len(search) == 4:
        best_hpo = max(search, key=lambda pair: pair[1]["validation"]["accuracy"])[0]
        combo.update({key: best_hpo[key] for key in ["lr", "weight_decay"]})
    outputs = []
    for identifier, source in [("F00_baseline", baseline), ("F01_best_single", best_single), ("F02_combination", combo)]:
        c = {**deepcopy(source), "id": identifier, "epochs": 180, "group": "confirm", "report_section": "4.7.1 ",
             "comparison": "F00_baseline" if identifier != "F00_baseline" else None, "patience": 0}
        outputs.append(str(save_config(c, "confirm").relative_to(ROOT)))
    write_json(ROOT / "results" / "combination_selection.json", {
        "basis": "validation only", "best_single": best_single["id"], "attention_source": attention["id"],
        "augmentation_source": augmentation["id"], "loss_source": loss["id"], "schedule_source": schedule["id"],
        "configs": outputs, "note": "Combination must be tested; individual gains are not assumed additive."})
    print("Created confirmation candidates", flush=True)


def select_final():
    if (ROOT / "results" / "freeze.json").exists():
        raise ValueError("Test protocol already frozen")
    values = [(c, s) for c, s in completed_configs() if c.get("group") == "confirm"]
    if len(values) != 3:
        raise ValueError("Complete all three confirmation candidates first")
    winner, summary = max(values, key=lambda pair: pair[1]["validation"]["accuracy"])
    baseline = next(c for c, s in values if c["id"] == "F00_baseline")
    outputs = []
    # Three independent confirmation seeds, separate from seed42 used for selection.
    for seed in [43, 44, 45]:
        for label, source in [("baseline", baseline), ("final", winner)]:
            config = {**deepcopy(source), "id": f"R_{label}_seed{seed}", "seed": seed,
                      "group": "repeat", "report_section": "4.15.3 ",
                      "comparison": f"R_baseline_seed{seed}" if label == "final" else None}
            outputs.append(str(save_config(config, "repeat").relative_to(ROOT)))
    alternatives = {"no_attention": {"attention": "none"}, "basic_augmentation": {"augmentation": "basic"},
                    "ce_loss": {"loss": "ce"}, "no_ema": {"ema": False},
                    "constant_lr": {"scheduler": "constant", "warmup": 0}}
    skipped = []
    for label, change in alternatives.items():
        if all(winner.get(k) == v for k, v in change.items()):
            skipped.append({"ablation": label, "reason": "Selected configuration already has this setting; reuse it."})
            continue
        c = {**deepcopy(winner), **change, "id": f"G_{label}", "group": "ablation",
             "report_section": "4.7.4 ", "comparison": winner["id"]}
        outputs.append(str(save_config(c, "ablation").relative_to(ROOT)))
    # Architecture, data, input and optimization matched between the two student runs.
    student = {**BASE, "model": "mobilenet", "image_size": winner.get("image_size", 32),
               "epochs": 180, "group": "distillation", "report_section": "4.8.4 "}
    for label, extra in [("standalone", {}), ("kd", {"teacher": winner["id"], "distill_temperature": 4., "distill_alpha": .5})]:
        c = {**student, **extra, "id": f"I_student_{label}",
             "comparison": "I_student_standalone" if label == "kd" else None}
        outputs.append(str(save_config(c, "distillation").relative_to(ROOT)))
    # Fix the common time budget using already observed baseline timing before these runs start.
    pilot_history = ROOT / "runs" / "P11_resnet18_cuda" / "history.csv"
    if pilot_history.exists():
        with pilot_history.open(encoding="utf-8-sig") as handle:
            pilot_rows = list(csv.DictReader(handle))
        stable_epochs = pilot_rows[1:] or pilot_rows
        budget = max(60, round(sum(float(row["epoch_seconds"]) for row in stable_epochs) / len(stable_epochs) * 180))
        budget_basis = "Exclusive-GPU ResNet pilot mean stable epoch time × 180, fixed before timed runs"
    else:
        budget = max(60, round(next(s["elapsed_seconds"] for c, s in values if c["id"] == "F00_baseline")))
        budget_basis = "Observed baseline confirmation time, fixed before timed runs"
    for label, source in [("baseline", baseline), ("final", winner)]:
        c = {**deepcopy(source), "id": f"M_time_{label}", "epochs": 10000, "scheduler": "time_cosine", "warmup": 0,
             "time_warmup_fraction": .02,
             "max_seconds": budget, "group": "wall_clock", "report_section": "4.14.2 ",
             "comparison": "M_time_baseline" if label == "final" else None}
        outputs.append(str(save_config(c, "wall_clock").relative_to(ROOT)))
    write_json(ROOT / "results" / "final_selection.json", {
        "basis": "validation only", "selected_run": winner["id"], "validation_accuracy": summary["validation"]["accuracy"],
        "configs": outputs, "skipped_duplicate_ablations": skipped, "wall_clock_budget_seconds": budget,
        "wall_clock_budget_basis": budget_basis,
        "uncertainty_policy": "Seeds43/44/45 provide confirmation; seed42 was used for selection."})
    print(f"Selected {winner['id']} from validation; materialized {len(outputs)} configs", flush=True)

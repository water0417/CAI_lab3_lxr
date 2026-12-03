"""After final evaluation, measure complete predictors on an exclusive GPU."""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from lab3.common import environment, seed_everything, write_csv, write_json
from lab3.data import BatchTransform
from lab3.evaluate import load_run, validated_protocol
from lab3.train import autocast_context


def main():
    if json.loads((ROOT/"results/orchestrator_status.json").read_text())["state"] not in ["completed","postprocessing"]:
        raise RuntimeError("Finish all training/evaluation before exclusive predictor timing")
    protocol = validated_protocol()
    seed_everything(20261201, 8)
    device = torch.device("cuda")
    final = protocol["final_run"]
    modes = [("custom_cnn", ["A01_cnn"], False, "runs/A01_cnn/test_metrics.json"),
             ("baseline_resnet", ["F00_baseline"], False, "runs/F00_baseline/test_metrics.json"),
             ("final_single", [final], False, f"runs/{final}/test_metrics.json"),
             ("distilled_student", ["I_student_kd"], False, "runs/I_student_kd/test_metrics.json"),
             ("final_tta", [final], True, f"runs/{final}/test_tta_metrics.json"),
             ("ensemble", protocol["ensemble_members"], False, "results/ensemble/test_metrics.json"),
             ("ensemble_tta", protocol["ensemble_members"], True, "results/ensemble/test_tta_metrics.json")]
    loaded = {}
    for identifier in {name for _, members, _, _ in modes for name in members}:
        _, config, model, _ = load_run(identifier, "cuda")
        loaded[identifier] = (config, model, BatchTransform(config, device))
    with np.load(ROOT/"data/cifar10.npz") as data:
        images = torch.from_numpy(np.ascontiguousarray(data["test_images"][:128].transpose(0,3,1,2)))
    records, raw = [], []
    with torch.inference_mode():
        for batch_size in [1, 128]:
            batch = images[:batch_size]
            for mode, members, tta, metrics_path in modes:
                durations = []
                for repetition in range(60):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    probabilities = []
                    for identifier in members:
                        config, model, transform = loaded[identifier]
                        x = transform(batch)
                        with autocast_context(config, device):
                            p = model(x).float().softmax(1)
                            if tta:
                                p = (p+model(x.flip(-1)).float().softmax(1))/2
                        probabilities.append(p)
                    probability = torch.stack(probabilities).mean(0)
                    torch.cuda.synchronize()
                    duration = time.perf_counter()-started
                    if repetition >= 10:
                        durations.append(duration)
                        raw.append({"mode": mode, "batch_size": batch_size, "repetition": repetition-9,
                                    "seconds": duration})
                metric = json.loads((ROOT/metrics_path).read_text())
                record = {"mode": mode, "batch_size": batch_size, "members": ",".join(members), "tta": tta,
                          "test_accuracy": metric["accuracy"], "median_batch_ms": 1000*float(np.median(durations)),
                          "p95_batch_ms": 1000*float(np.quantile(durations,.95)),
                          "median_amortized_ms_per_image": 1000*float(np.median(durations))/batch_size,
                          "images_per_second": batch_size/float(np.median(durations)),
                          "parameters_in_predictor": sum(sum(p.numel() for p in loaded[name][1].parameters()) for name in members),
                          "scope": "CPU uint8 batch to normalized/resized GPU probabilities; includes H2D, all members, optional TTA and fusion"}
                records.append(record)
                print(record, flush=True)
    write_csv(ROOT/"results/predictor_timing.csv",records)
    write_csv(ROOT/"results/predictor_timing_raw.csv",raw)
    write_json(ROOT/"results/predictor_timing.json",{"environment":environment(),"records":records,
               "warmup":10,"measured_repetitions":50,"input_source_indices":list(range(128)),
               "gpu_shared":False,"accuracy_source":"Frozen official-test evaluation; not tuning"})


if __name__=="__main__":
    main()

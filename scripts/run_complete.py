"""Resource-aware complete experiment orchestration, without stored credentials."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab3.common import write_json


def event(kind, **fields):
    value = {"at": datetime.now().astimezone().isoformat(), "event": kind, **fields}
    with (ROOT / "logs" / "orchestration.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False) + "\n")
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run_stage(paths, stage, concurrency):
    queue = list(paths)
    running = []
    retries = {}
    event("stage_started", stage=stage, configs=len(queue), concurrent_jobs=concurrency)
    while queue or running:
        while queue and len(running) < concurrency:
            path = queue.pop(0)
            config = json.loads(path.read_text(encoding="utf-8"))
            status_path = ROOT / "runs" / config["id"] / "status.json"
            if status_path.exists() and json.loads(status_path.read_text(encoding="utf-8"))["state"] == "completed":
                event("reused_completed", id=config["id"])
                continue
            log = (ROOT / "logs" / f"{config['id']}.log").open("a", encoding="utf-8")
            env = {**os.environ, "LAB3_PARALLEL": "1" if concurrency > 1 else "0",
                   "LAB3_CONCURRENT_JOBS": str(concurrency), "PYTHONUNBUFFERED": "1"}
            process = subprocess.Popen([sys.executable, "-u", "-m", "lab3.cli", "train", str(path), "--resume"],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((path, config, process, log))
            event("training_started", id=config["id"], pid=process.pid, stage=stage,
                  gpu_shared=concurrency > 1)
        for item in list(running):
            path, config, process, log = item
            code = process.poll()
            if code is None:
                continue
            log.close()
            running.remove(item)
            if code:
                attempts = retries.get(config["id"], 0)
                event("training_failed", id=config["id"], exit_code=code, attempts=attempts + 1)
                if attempts < 1:
                    retries[config["id"]] = attempts + 1
                    queue.append(path)
                else:
                    # Preserve other active jobs; a rerun will reuse their checkpoints.
                    for _, _, other, other_log in running:
                        other.wait()
                        other_log.close()
                    raise RuntimeError(f"Repeated failure: {config['id']}; inspect logs/{config['id']}.log")
            else:
                event("training_completed", id=config["id"], stage=stage)
        write_json(ROOT / "results" / "orchestrator_status.json", {"state": "training", "stage": stage,
                   "active": [{"id": c["id"], "pid": p.pid} for _, c, p, _ in running],
                   "pending": len(queue), "concurrent_jobs": concurrency})
        if queue or running:
            time.sleep(3)
    from lab3.compare import plot_comparisons
    from lab3.report import refresh
    plot_comparisons()
    refresh()
    event("stage_completed", stage=stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    (ROOT / "logs").mkdir(exist_ok=True)
    from lab3.select import select_combinations, select_final
    from lab3.evaluate import freeze_protocol, evaluate_all
    from lab3.cli import audit
    try:
        run_stage(sorted((ROOT / "configs" / "screen").glob("*.json")), "screen", args.jobs)
        if not (ROOT / "results" / "combination_selection.json").exists():
            select_combinations()
        run_stage(sorted((ROOT / "configs" / "confirm").glob("*.json")), "confirm", args.jobs)
        if not (ROOT / "results" / "final_selection.json").exists():
            select_final()
        independent = []
        for stage in ["ablation", "repeat", "distillation"]:
            independent.extend(sorted((ROOT / "configs" / stage).glob("*.json")))
        run_stage(independent, "ablation_repeat_distillation", args.jobs)
        # Fair time-budget comparison and every final inference timing use exclusive GPU.
        run_stage(sorted((ROOT / "configs" / "wall_clock").glob("*.json")), "exclusive_time_budget", 1)
        audit()
        if not (ROOT / "results" / "freeze.json").exists():
            freeze_protocol()
        write_json(ROOT / "results" / "orchestrator_status.json", {"state": "evaluating", "gpu_shared": False})
        evaluate_all()
        audit()
        write_json(ROOT / "results" / "orchestrator_status.json", {"state": "completed"})
        event("all_completed")
    except Exception as error:
        write_json(ROOT / "results" / "orchestrator_status.json", {"state": "failed", "error": str(error)})
        event("orchestration_failed", error=str(error))
        raise


if __name__ == "__main__":
    main()

"""Check whether two independent jobs improve aggregate throughput."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab3.common import write_json
from lab3.plan import BASE

jobs = []
started = time.perf_counter()
for seed in [46, 47]:
    config = {**BASE, "id": f"P20_parallel_resnet_seed{seed}", "epochs": 3, "seed": seed,
              "purpose": "pilot", "group": "concurrency_preflight", "report_section": "4.14.5 "}
    path = ROOT / "configs" / "gpu_preflight" / f"{config['id']}.json"
    write_json(path, config)
    log = (ROOT / "logs" / f"{config['id']}.log").open("a")
    env = {**os.environ, "LAB3_PARALLEL": "1", "LAB3_CONCURRENT_JOBS": "2", "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen([sys.executable, "-u", "-m", "lab3.cli", "train", str(path), "--resume"],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    jobs.append((config, process, log))
for config, process, log in jobs:
    code = process.wait()
    log.close()
    if code:
        raise RuntimeError(f"{config['id']} failed; inspect its log")
wall = time.perf_counter() - started
rows = []
for config, _, _ in jobs:
    summary = json.loads((ROOT / "runs" / config["id"] / "summary.json").read_text())
    rows.append({"id": config["id"], "elapsed_seconds": summary["elapsed_seconds"]})
write_json(ROOT / "results" / "concurrency_benchmark.json", {"jobs": rows, "total_wall_seconds": wall,
           "epochs_completed": 6, "gpu_job_limit": 2, "note": "Shared-GPU times cannot establish isolated model efficiency."})
print(json.dumps({"total_wall_seconds": wall, "jobs": rows}), flush=True)

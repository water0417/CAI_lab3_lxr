"""Run hardware timing and real full-data short pilots before formal training."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab3.cli import benchmark
from lab3.common import environment, write_json
from lab3.plan import BASE
from lab3.train import train


def main():
    write_json(ROOT / "results" / "environment.json", environment())
    benchmark("cuda", steps=20)
    for number, name in enumerate(["cnn", "resnet18", "mobilenet"], 10):
        config = {**BASE, "id": f"P{number}_{name}_cuda", "model": name, "epochs": 3,
                  "purpose": "pilot", "group": "gpu_preflight", "report_section": "4.14.5 "}
        write_json(ROOT / "configs" / "gpu_preflight" / f"{config['id']}.json", config)
        train(config, resume=True)
    print("GPU_PREFLIGHT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

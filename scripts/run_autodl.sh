#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TORCH_HOME="$PWD/cache/torch"
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export PYTHONUNBUFFERED=1
mkdir -p logs cache/matplotlib
python -m lab3.cli doctor
python -c 'import torch; assert torch.cuda.is_available(), "CUDA PyTorch is required"; print(torch.cuda.get_device_name(0))'
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m lab3.cli all 2>&1 | tee -a logs/full_experiment.log

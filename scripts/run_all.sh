#!/usr/bin/env bash
set -euo pipefail

python3 scripts/generate_data.py
python3 scripts/train.py --config configs/default.yaml
python3 scripts/evaluate.py --config configs/default.yaml --ckpt checkpoints/best.pt

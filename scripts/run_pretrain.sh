#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
accelerate launch --config_file configs/hf_accelerate_config.yaml \
    scripts/pretrain.py --pretrain_config_path configs/pretrain_configs.yaml \
    --default_config_path configs/default.yaml

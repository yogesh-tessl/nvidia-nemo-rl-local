#!/usr/bin/env bash
# Run GRPO dialog training on bare metal.
#
# Usage:
#   bash scripts/run-bare-metal.sh --gpus 2,3,4,5,6,7
#   bash scripts/run-bare-metal.sh --gpus 4,5,6,7 --data car_sales_easy.jsonl
#
# Prerequisites:
#   - Run scripts/setup-bare-metal.sh first
#   - OPENAI_API_KEY env var set
#   - wandb logged in (optional, for monitoring)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Defaults
GPUS="2,3,4,5,6,7"
DATA="3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train.jsonl"
CONFIG="patronus/scripts/envs/dialog/configs/grpo_dialog.yaml"
EXTRA_OVERRIDES=""

# Parse args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)       GPUS="$2"; shift 2 ;;
        --data)       DATA="3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/$2"; shift 2 ;;
        --config)     CONFIG="$2"; shift 2 ;;
        --)           shift; EXTRA_OVERRIDES="$*"; break ;;
        *)            echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Count GPUs
NUM_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)

# LD_LIBRARY_PATH fix for CUDA 12.8/12.9 mismatch
NVJITLINK_PATH="$REPO_ROOT/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib"
if [ -d "$NVJITLINK_PATH" ]; then
    export LD_LIBRARY_PATH="$NVJITLINK_PATH:${LD_LIBRARY_PATH:-}"
fi

echo "=== GRPO Dialog Training ==="
echo "  GPUs: $GPUS ($NUM_GPUS total)"
echo "  Data: $DATA"
echo "  Config: $CONFIG"
echo ""

CUDA_VISIBLE_DEVICES="$GPUS" \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config "$CONFIG" \
    data.train.data_path="$DATA" \
    cluster.gpus_per_node="$NUM_GPUS" \
    $EXTRA_OVERRIDES

#!/usr/bin/env bash
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Kubeflow pipeline entrypoint for NeMo RL training.
#
# Reads config from a mount path, applies overrides,
# runs training via run-training.sh, and copies outputs back to the mount.
#
# Usage:
#   patronus/scripts/kubeflow-entrypoint.sh \
#       --algorithm sft \
#       --config-path "/mnt/s3/configs/nvidia-nemo-rl/example_sft.yaml" \
#       --nemo-rl-overrides "key1=val1 key2=val2" \
#       --config-overrides "data.train.data_path=/mnt/s3/data/train.jsonl checkpointing.checkpoint_dir=/mnt/s3/ckpt"

set -euo pipefail

ALGORITHM=""
CONFIG_PATH=""
NEMO_RL_OVERRIDES=""
CONFIG_OVERRIDES=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --algorithm)          ALGORITHM="$2"; shift 2 ;;
        --config-path)        CONFIG_PATH="$2"; shift 2 ;;
        --nemo-rl-overrides)  NEMO_RL_OVERRIDES="$2"; shift 2 ;;
        --config-overrides)   CONFIG_OVERRIDES="$2"; shift 2 ;;
        *)                    echo "ERROR: Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$ALGORITHM" ]]; then
    echo "ERROR: --algorithm is required" >&2; exit 1
fi
if [[ -z "$CONFIG_PATH" ]]; then
    echo "ERROR: --config-path is required" >&2; exit 1
fi

echo "=== NeMo RL Training Parameters ==="
echo "Algorithm:         $ALGORITHM"
echo "Config path:       $CONFIG_PATH"
echo "NeMo RL overrides: $NEMO_RL_OVERRIDES"
echo "Config overrides:  $CONFIG_OVERRIDES"
echo "==================================="

# --- Environment ---
# HF_HOME and PYTORCH_CUDA_ALLOC_CONF are controlled by the KFP component via
# env vars set before calling this entrypoint. Do NOT hardcode them here.
# Note: expandable_segments:True is incompatible with vLLM's CuMemAllocator
# memory pool (used by GRPO). See: pytorch/pytorch#147851

# --- Derive mount path from config path ---
CONFIG_MOUNT_PATH="$CONFIG_PATH"
CONFIG_FILENAME=$(basename "$CONFIG_MOUNT_PATH")

echo "Config mount path: $CONFIG_MOUNT_PATH"
ls -la "$CONFIG_MOUNT_PATH"

# --- Copy all configs from mount to /tmp/configs/ ---
CONFIG_DIR=$(dirname "$CONFIG_MOUNT_PATH")
mkdir -p /tmp/configs
cp "$CONFIG_DIR"/* /tmp/configs/
echo "=== /tmp/configs/ (copied from mount) ==="
ls -la /tmp/configs/
echo "=========================================="

# --- Apply config overrides ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Build --override flags from space-separated CONFIG_OVERRIDES (key=value key=value ...)
OVERRIDE_FLAGS=""
if [[ -n "$CONFIG_OVERRIDES" ]]; then
    for ov in $CONFIG_OVERRIDES; do
        OVERRIDE_FLAGS="$OVERRIDE_FLAGS --override $ov"
    done
fi

python3 "$SCRIPT_DIR/prepare-config.py" \
    --config-path "/tmp/configs/$CONFIG_FILENAME" \
    --output-path "/tmp/configs/$CONFIG_FILENAME" \
    --env-output /tmp/mount_paths.env \
    $OVERRIDE_FLAGS

# --- Prepare directories ---
source /tmp/mount_paths.env
LOCAL_CHECKPOINT_DIR=/tmp/checkpoints
LOCAL_LOG_DIR=/tmp/logs
mkdir -p "$LOCAL_CHECKPOINT_DIR" "$LOCAL_LOG_DIR" "$CHECKPOINT_MOUNT"

echo "=== Directories ==="
echo "  Local checkpoints: $LOCAL_CHECKPOINT_DIR"
echo "  Local logs:        $LOCAL_LOG_DIR"
echo "  Mount target:      $CHECKPOINT_MOUNT"
echo "==================="

# --- Run training ---
"$SCRIPT_DIR/run-training.sh" \
    --algorithm "$ALGORITHM" \
    --config "/tmp/configs/$CONFIG_FILENAME" \
    --checkpoint-dir "$LOCAL_CHECKPOINT_DIR" \
    --log-dir "$LOCAL_LOG_DIR" \
    -- $NEMO_RL_OVERRIDES 2>&1 | tee "$LOCAL_LOG_DIR/train.log"

# --- Copy outputs to mount ---
echo "=== Copying outputs to mount ==="

LOG_MOUNT="$(dirname "$CHECKPOINT_MOUNT")/logs"
mkdir -p "$LOG_MOUNT"
mkdir -p "$CHECKPOINT_MOUNT"

echo "  Local checkpoints: $(ls -d "$LOCAL_CHECKPOINT_DIR"/*/ 2>/dev/null | wc -l) directories"
echo "  Local logs: $(ls "$LOCAL_LOG_DIR"/ 2>/dev/null | wc -l) files"

if ls "$LOCAL_CHECKPOINT_DIR"/*/ 1>/dev/null 2>&1; then
    echo "Copying checkpoints to $CHECKPOINT_MOUNT/ ..."
    for ckpt_dir in "$LOCAL_CHECKPOINT_DIR"/*/; do
        ckpt_name=$(basename "$ckpt_dir")
        echo "  Copying $ckpt_name ..."
        cp -rv "$ckpt_dir" "$CHECKPOINT_MOUNT/$ckpt_name/" || echo "ERROR: Failed to copy $ckpt_name"
    done
else
    echo "No checkpoints to copy"
fi

if ls "$LOCAL_LOG_DIR"/* 1>/dev/null 2>&1; then
    echo "Copying logs to $LOG_MOUNT/ ..."
    cp -rv "$LOCAL_LOG_DIR"/* "$LOG_MOUNT/" || echo "ERROR: Failed to copy logs"
else
    echo "No logs to copy"
fi

echo "=== Done ==="
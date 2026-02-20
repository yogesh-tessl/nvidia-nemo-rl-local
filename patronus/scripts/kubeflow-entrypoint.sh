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
# Reads config from an S3 mount, rewrites S3 URIs to local mount paths,
# runs training via run-training.sh, and copies outputs back to the mount.
#
# Usage:
#   patronus/scripts/kubeflow-entrypoint.sh \
#       --algorithm sft \
#       --config-s3-uri "s3://rl-platform-datasets/bartek-m/configs/sft.yaml" \
#       --nemo-rl-overrides "key1=val1 key2=val2" \
#       --config-overrides "data.train.data_path=/mnt/s3/data/train.jsonl checkpointing.checkpoint_dir=/mnt/s3/ckpt"
#
# Environment variables (optional):
#   S3_BUCKET   — S3 bucket name (default: rl-platform-datasets)
#   S3_PREFIX   — S3 key prefix (default: bartek-m)

set -euo pipefail

ALGORITHM=""
CONFIG_S3_URI=""
NEMO_RL_OVERRIDES=""
CONFIG_OVERRIDES=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --algorithm)          ALGORITHM="$2"; shift 2 ;;
        --config-s3-uri)      CONFIG_S3_URI="$2"; shift 2 ;;
        --nemo-rl-overrides)  NEMO_RL_OVERRIDES="$2"; shift 2 ;;
        --config-overrides)   CONFIG_OVERRIDES="$2"; shift 2 ;;
        *)                    echo "ERROR: Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$ALGORITHM" ]]; then
    echo "ERROR: --algorithm is required" >&2; exit 1
fi
if [[ -z "$CONFIG_S3_URI" ]]; then
    echo "ERROR: --config-s3-uri is required" >&2; exit 1
fi

S3_BUCKET="${S3_BUCKET:-rl-platform-datasets}"
S3_PREFIX="${S3_PREFIX:-bartek-m}"

echo "=== NeMo RL Training Parameters ==="
echo "Algorithm:         $ALGORITHM"
echo "Config S3 URI:     $CONFIG_S3_URI"
echo "NeMo RL overrides: $NEMO_RL_OVERRIDES"
echo "Config overrides:  $CONFIG_OVERRIDES"
echo "S3 bucket:         $S3_BUCKET"
echo "S3 prefix:         $S3_PREFIX"
echo "==================================="

# --- Environment ---
export HF_HOME=/tmp/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- Derive mount path from config S3 URI ---
CONFIG_REL_PATH="${CONFIG_S3_URI#s3://$S3_BUCKET/$S3_PREFIX/}"
CONFIG_MOUNT_PATH="/mnt/s3/$CONFIG_REL_PATH"
CONFIG_FILENAME=$(basename "$CONFIG_REL_PATH")

echo "Config mount path: $CONFIG_MOUNT_PATH"
ls -la "$CONFIG_MOUNT_PATH"

# --- Copy all configs from mount to /tmp/configs/ ---
CONFIG_DIR=$(dirname "$CONFIG_MOUNT_PATH")
mkdir -p /tmp/configs
cp "$CONFIG_DIR"/* /tmp/configs/
echo "=== /tmp/configs/ (copied from mount) ==="
ls -la /tmp/configs/
echo "=========================================="

# --- Rewrite S3 URIs in config ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Build --override flags from space-separated CONFIG_OVERRIDES (key=value key=value ...)
OVERRIDE_FLAGS=""
if [[ -n "$CONFIG_OVERRIDES" ]]; then
    for ov in $CONFIG_OVERRIDES; do
        OVERRIDE_FLAGS="$OVERRIDE_FLAGS --override $ov"
    done
fi

python3 "$SCRIPT_DIR/rewrite-s3-config.py" \
    --config-path "/tmp/configs/$CONFIG_FILENAME" \
    --s3-prefix "s3://$S3_BUCKET/$S3_PREFIX/" \
    --mount-prefix "/mnt/s3/" \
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
echo "  S3 mount target:   $CHECKPOINT_MOUNT"
echo "==================="

# --- Run training ---
"$SCRIPT_DIR/run-training.sh" \
    --algorithm "$ALGORITHM" \
    --config "/tmp/configs/$CONFIG_FILENAME" \
    --checkpoint-dir "$LOCAL_CHECKPOINT_DIR" \
    --log-dir "$LOCAL_LOG_DIR" \
    -- $NEMO_RL_OVERRIDES 2>&1 | tee "$LOCAL_LOG_DIR/train.log"

# --- Copy outputs to S3 mount ---
echo "=== Copying outputs to S3 mount ==="
cp -r "$LOCAL_CHECKPOINT_DIR"/* "$CHECKPOINT_MOUNT/" 2>/dev/null || echo "No checkpoints to copy"
cp -r "$LOCAL_LOG_DIR"/* "$CHECKPOINT_MOUNT/../logs/" 2>/dev/null || echo "No logs to copy"
echo "=== Done ==="
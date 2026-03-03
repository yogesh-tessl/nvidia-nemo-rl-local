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

# Dry-run test for the config preparation pipeline used by kubeflow-entrypoint.sh.
#
# Copies the config to a temp directory, applies overrides via prepare-config.py,
# and prints the resulting config. Does not run training.
#
# Usage:
#   bash patronus/scripts/test_entrypoint.sh \
#       --config-path patronus/scripts/algorithms/sft/configs/sft.yaml \
#       --config-overrides "data.train.data_path=/mnt/s3/data/train.jsonl checkpointing.checkpoint_dir=/mnt/s3/ckpt/run-1"
#
#   # Defaults to the SFT config if no args given:
#   bash patronus/scripts/test_entrypoint.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# --- Parse args ---
CONFIG_PATH=""
CONFIG_OVERRIDES=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config-path)        CONFIG_PATH="$2"; shift 2 ;;
        --config-overrides)   CONFIG_OVERRIDES="$2"; shift 2 ;;
        *)                    echo "ERROR: Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# Default config if not specified
if [[ -z "$CONFIG_PATH" ]]; then
    CONFIG_PATH="$SCRIPT_DIR/algorithms/sft/configs/sft.yaml"
fi

# Resolve relative paths
if [[ "$CONFIG_PATH" != /* ]]; then
    CONFIG_PATH="$REPO_ROOT/$CONFIG_PATH"
fi

if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "ERROR: Config not found: $CONFIG_PATH" >&2
    exit 1
fi

# --- Setup temp dir ---
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

CONFIG_FILENAME=$(basename "$CONFIG_PATH")
TMP_CONFIG="$TMP_DIR/$CONFIG_FILENAME"
TMP_ENV="$TMP_DIR/mount_paths.env"

# Copy config to temp (mirrors what kubeflow-entrypoint.sh does)
cp "$CONFIG_PATH" "$TMP_CONFIG"

# Build --override flags
OVERRIDE_FLAGS=""
if [[ -n "$CONFIG_OVERRIDES" ]]; then
    for ov in $CONFIG_OVERRIDES; do
        OVERRIDE_FLAGS="$OVERRIDE_FLAGS --override $ov"
    done
fi

# Run prepare-config.py
python3 "$SCRIPT_DIR/prepare-config.py" \
    --config-path "$TMP_CONFIG" \
    --output-path "$TMP_CONFIG" \
    --env-output "$TMP_ENV" \
    $OVERRIDE_FLAGS 2>&1

# --- Print results ---
echo "=== Input ==="
echo "Config:            $CONFIG_PATH"
echo "Config overrides:  ${CONFIG_OVERRIDES:-(none)}"
echo ""
echo "=== Prepared config ==="
cat "$TMP_CONFIG"
echo ""
echo "=== Mount paths ==="
cat "$TMP_ENV"

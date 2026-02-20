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

# Generic NeMo RL training wrapper.
#
# Selects the entry point by algorithm name and forwards config + overrides.
#
# Usage:
#   patronus/scripts/run-training.sh \
#       --algorithm sft \
#       --config /tmp/configs/sft.yaml \
#       --checkpoint-dir /tmp/checkpoints \
#       --log-dir /tmp/logs \
#       -- key1=val1 key2=val2

set -euo pipefail

ALGORITHM=""
CONFIG=""
CHECKPOINT_DIR=""
LOG_DIR=""
OVERRIDES=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --algorithm)       ALGORITHM="$2"; shift 2 ;;
        --config)          CONFIG="$2"; shift 2 ;;
        --checkpoint-dir)  CHECKPOINT_DIR="$2"; shift 2 ;;
        --log-dir)         LOG_DIR="$2"; shift 2 ;;
        --)                shift; OVERRIDES="$*"; break ;;
        *)                 echo "ERROR: Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$ALGORITHM" ]]; then
    echo "ERROR: --algorithm is required" >&2
    exit 1
fi
if [[ -z "$CONFIG" ]]; then
    echo "ERROR: --config is required" >&2
    exit 1
fi

# Select entry point
case "$ALGORITHM" in
    sft)           ENTRY="examples/run_sft.py" ;;
    grpo)          ENTRY="examples/run_grpo.py" ;;
    dpo)           ENTRY="examples/run_dpo.py" ;;
    rm)            ENTRY="examples/run_rm.py" ;;
    distillation)  ENTRY="examples/run_distillation.py" ;;
    eval)          ENTRY="examples/run_eval.py" ;;
    vlm_sft)       ENTRY="examples/run_vlm_sft.py" ;;
    vlm_grpo)      ENTRY="examples/run_vlm_grpo.py" ;;
    *)             echo "ERROR: Unknown algorithm '$ALGORITHM'. Supported: sft, grpo, dpo, rm, distillation, eval, vlm_sft, vlm_grpo" >&2; exit 1 ;;
esac

cd /opt/nemo-rl

CMD="uv run python $ENTRY --config $CONFIG"
[[ -n "$CHECKPOINT_DIR" ]] && CMD="$CMD checkpointing.checkpoint_dir=$CHECKPOINT_DIR"
[[ -n "$LOG_DIR" ]] && CMD="$CMD logger.log_dir=$LOG_DIR"
[[ -n "$OVERRIDES" ]] && CMD="$CMD $OVERRIDES"

echo "=== Running: $CMD ==="
eval "$CMD"
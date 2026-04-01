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
    sft)           ENTRY="patronus/scripts/algorithms/sft/run_sft.py" ;;
    grpo_wordle)                ENTRY="patronus/scripts/envs/wordle/run_grpo_wordle.py" ;;
    # grpo_codebase_exploration is disabled — EKS nodes use containerd (no Docker daemon),
    # and KFP v2 blocks privileged containers, so MCP sandbox containers cannot be spawned
    # from within the training pod. See: patronus/documentation/architecture/scaling-grpo-codebase-exploration.md
    # grpo_codebase_exploration)
    #     ENTRY="patronus/scripts/envs/codebase_exploration/run_grpo_codebase_exploration.py"
    #
    #     NEMO_GYM=3rdparty/Gym-workspace/Gym
    #     DEPS=patronus/scripts/dependencies
    #     cp -r "$DEPS/resources_servers/patronus_mcp_agent"  "$NEMO_GYM/resources_servers/"
    #     cp -r "$DEPS/responses_api_agents/patronus_mcp_agent" "$NEMO_GYM/responses_api_agents/"
    #     cp -r "$DEPS/responses_api_models/vllm_model"       "$NEMO_GYM/responses_api_models/"
    #     cp -r "$DEPS/patronus-nemo-gym-integrations"         "$NEMO_GYM/"
    #
    #     uv pip install "$DEPS/patronus-nemo-gym-integrations[mcp]"
    #     ;;
    grpo_dialog)
        ENTRY="patronus/scripts/envs/dialog/run_grpo_dialog.py"

        NEMO_GYM=3rdparty/Gym-workspace/Gym
        DEPS=patronus/scripts/dependencies
        cp -r "$DEPS/resources_servers/patronus_dialog"        "$NEMO_GYM/resources_servers/"
        cp -r "$DEPS/responses_api_agents/patronus_dialog_agent" "$NEMO_GYM/responses_api_agents/"
#        cp -r "$DEPS/responses_api_models/vllm_model"          "$NEMO_GYM/responses_api_models/"
        cp -r "$DEPS/patronus-nemo-gym-integrations"            "$NEMO_GYM/"

        uv pip install "$DEPS/patronus-nemo-gym-integrations"
        ;;
    *)             echo "ERROR: Unknown algorithm '$ALGORITHM'. Supported: sft, grpo_wordle, grpo_dialog" >&2; exit 1 ;;
esac

cd /opt/nemo-rl

CMD="uv run python $ENTRY --config $CONFIG"
[[ -n "$CHECKPOINT_DIR" ]] && CMD="$CMD checkpointing.checkpoint_dir=$CHECKPOINT_DIR"
[[ -n "$LOG_DIR" ]] && CMD="$CMD logger.log_dir=$LOG_DIR"
[[ -n "$OVERRIDES" ]] && CMD="$CMD $OVERRIDES"

echo "=== Running: $CMD ==="
eval "$CMD"
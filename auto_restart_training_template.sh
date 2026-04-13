#!/bin/bash
# Auto-restart GRPO training through vLLM crash-restart cycles.
# Continues until target step is reached or max restarts exceeded.

TARGET_STEP=${1:-125}
MAX_RESTARTS=${2:-20}
DATA_PATH="${DATA_PATH:-3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train_v3.jsonl}"
CONFIG="patronus/scripts/envs/dialog/configs/grpo_dialog.yaml"
RESULTS_DIR="${RESULTS_DIR:-results/grpo-dialog-sft}"
LOG_FILE="/workspace/yoshinari/auto_restart_log_sft.txt"

cd /workspace/yoshinari/nvidia-nemo-rl

echo "=== Auto-restart training started at $(date) ===" | tee -a "$LOG_FILE"
echo "Target step: $TARGET_STEP, Max restarts: $MAX_RESTARTS" | tee -a "$LOG_FILE"

for attempt in $(seq 1 $MAX_RESTARTS); do
    # Get current latest checkpoint
    latest_step=$(ls -d ${RESULTS_DIR}/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1)
    latest_step=${latest_step:-0}

    if [ "$latest_step" -ge "$TARGET_STEP" ]; then
        echo "=== Reached target step $TARGET_STEP (current: $latest_step). Done! ===" | tee -a "$LOG_FILE"
        break
    fi

    echo "" | tee -a "$LOG_FILE"
    echo "=== Attempt $attempt at $(date) — resuming from step $latest_step ===" | tee -a "$LOG_FILE"

    # Clean up Ray
    pkill -9 -f "ray::" 2>/dev/null
    sleep 3
    rm -rf /workspace/yoshinari/tmp/ray/ray/ /tmp/ray/

    # Verify GPUs are clear
    gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')
    if [ "$gpu_mem" -gt 1000 ]; then
        echo "WARNING: GPUs not clear (${gpu_mem} MiB used), waiting 10s..." | tee -a "$LOG_FILE"
        sleep 10
        gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')
        if [ "$gpu_mem" -gt 1000 ]; then
            echo "ERROR: GPUs still not clear. Skipping this attempt." | tee -a "$LOG_FILE"
            continue
        fi
    fi

    # Run training
    HF_HUB_OFFLINE=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HF_TOKEN=${HF_TOKEN:?Set HF_TOKEN env var} \
    WANDB_API_KEY=${WANDB_API_KEY:?Set WANDB_API_KEY env var} \
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
    LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
    RAY_TMPDIR=/workspace/yoshinari/tmp/ray \
    RAY_ROTATION_MAX_BYTES=754974720 \
    RAY_ROTATION_BACKUP_COUNT=3 \
    uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
        --config "$CONFIG" \
        data.train.data_path="$DATA_PATH" \
        cluster.gpus_per_node=8 \
        grpo.max_num_steps=150 \
        grpo.max_num_epochs=7

    exit_code=$?
    new_step=$(ls -d ${RESULTS_DIR}/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1)
    new_step=${new_step:-0}

    # Log rewards for the segment
    latest_exp=$(ls -dt logs/grpo-dialog/exp_*/ 2>/dev/null | head -1)
    step_count=$(ls ${latest_exp}train_data_step*.jsonl 2>/dev/null | wc -l)

    echo "  Exit code: $exit_code, advanced to step $new_step ($step_count training steps this segment)" | tee -a "$LOG_FILE"

    # Quick reward summary
    if [ -n "$latest_exp" ]; then
        python3 -c "
import json, glob, sys
files = sorted(glob.glob('${latest_exp}train_data_step*.jsonl'))
if not files:
    sys.exit(0)
all_rewards = []
for f in files:
    rewards = []
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            r = d.get('reward', d.get('rewards', [None]))[0] if isinstance(d.get('rewards'), list) else d.get('reward', None)
            if r is not None:
                rewards.append(r)
                all_rewards.append(r)
    if rewards:
        step = f.split('step')[-1].replace('.jsonl','')
        perfects = sum(1 for r in rewards if r == 1.0)
        print(f'    Step {step}: mean={sum(rewards)/len(rewards):.3f}, {perfects} perfect')
if all_rewards:
    print(f'  Segment avg: {sum(all_rewards)/len(all_rewards):.3f}, total perfects: {sum(1 for r in all_rewards if r==1.0)}')
" 2>/dev/null | tee -a "$LOG_FILE"
    fi

    # Check for validation
    for val_file in ${latest_exp}val_data_step*.jsonl; do
        if [ -f "$val_file" ]; then
            python3 -c "
import json, sys
rewards = []
with open(sys.argv[1]) as f:
    for line in f:
        d = json.loads(line)
        r = d.get('reward', d.get('rewards', [None]))[0] if isinstance(d.get('rewards'), list) else d.get('reward', None)
        if r is not None: rewards.append(r)
perfects = sum(1 for r in rewards if r == 1.0)
step = sys.argv[1].split('step')[-1].replace('.jsonl','')
print(f'  VAL step {step}: mean={sum(rewards)/len(rewards):.3f}, {perfects} perfect, n={len(rewards)}')
" "$val_file" 2>/dev/null | tee -a "$LOG_FILE"
        fi
    done

    sleep 5
done

echo "" | tee -a "$LOG_FILE"
echo "=== Auto-restart finished at $(date) ===" | tee -a "$LOG_FILE"
echo "Final checkpoint: step $(ls -d ${RESULTS_DIR}/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1)" | tee -a "$LOG_FILE"

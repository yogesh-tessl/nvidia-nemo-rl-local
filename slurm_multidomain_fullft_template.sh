#!/bin/bash
#SBATCH --job-name=grpo-4b-multidomain
#SBATCH --nodes=1
#SBATCH --nodelist=node-5
#SBATCH --gres=gpu:8
#SBATCH --partition=gpu
#SBATCH --time=12:00:00
#SBATCH --output=/workspace/yoshinari/slurm_multidomain_%j.log
#SBATCH --error=/workspace/yoshinari/slurm_multidomain_%j.err

# Full FT + KL=0.08 + multi-domain v5 (187 tasks, 5 domains)
# Auto-restart loop within slurm job

TARGET_STEP=150
MAX_RESTARTS=25
CONFIG="patronus/scripts/envs/dialog/configs/grpo_dialog_4b_fullft_multidomain.yaml"
DATA_PATH="3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/multi_domain_train_v5.jsonl"
RESULTS_DIR="results/grpo-dialog-4b-fullft-multidomain"
LOG_FILE="/workspace/yoshinari/auto_restart_log_4b_multidomain_slurm.txt"

cd /workspace/yoshinari/nvidia-nemo-rl

echo "=== Slurm multi-domain training started at $(date) ===" | tee -a "$LOG_FILE"
echo "Job ID: $SLURM_JOB_ID, Node: $(hostname)" | tee -a "$LOG_FILE"
echo "Config: Full FT + KL=0.08 + v5 (187 tasks, 5 domains)" | tee -a "$LOG_FILE"
echo "Target: step $TARGET_STEP" | tee -a "$LOG_FILE"

for attempt in $(seq 1 $MAX_RESTARTS); do
    latest_step=$(ls -d ${RESULTS_DIR}/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1)
    latest_step=${latest_step:-0}

    if [ "$latest_step" -ge "$TARGET_STEP" ]; then
        echo "=== Reached target step $TARGET_STEP (current: $latest_step). Done! ===" | tee -a "$LOG_FILE"
        break
    fi

    echo "" | tee -a "$LOG_FILE"
    echo "=== Attempt $attempt at $(date) — resuming from step $latest_step ===" | tee -a "$LOG_FILE"

    # Cleanup
    pkill -9 -f "ray::" 2>/dev/null; sleep 3
    ps aux | grep "VLLM::EngineCore\|RayWorker" | grep -v grep | awk '{print $2}' | while read pid; do kill -9 $pid 2>/dev/null; done
    sleep 3
    rm -rf /workspace/yoshinari/tmp/ray/ray/

    # Run training
    HF_HUB_OFFLINE=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HF_TOKEN=${HF_TOKEN} \
    WANDB_API_KEY=${WANDB_API_KEY} \
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
    LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
    RAY_TMPDIR=/workspace/yoshinari/tmp/ray \
    RAY_ROTATION_MAX_BYTES=754974720 \
    RAY_ROTATION_BACKUP_COUNT=3 \
    uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
        --config "$CONFIG" \
        cluster.gpus_per_node=8 \
        grpo.max_num_steps=200 \
        grpo.max_num_epochs=7

    exit_code=$?
    new_step=$(ls -d ${RESULTS_DIR}/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1)
    new_step=${new_step:-0}

    echo "  Exit code: $exit_code, advanced to step $new_step" | tee -a "$LOG_FILE"

    # Log rewards
    latest_exp=$(ls -dt logs/grpo-dialog-4b-fullft-multidomain/exp_*/ 2>/dev/null | head -1)
    if [ -n "$latest_exp" ]; then
        python3 -c "
import json, glob
for f in sorted(glob.glob('${latest_exp}train_data_step*.jsonl')):
    rewards = []
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            r = d.get('reward', d.get('rewards',[None]))[0] if isinstance(d.get('rewards'),list) else d.get('reward',None)
            if r is not None: rewards.append(r)
    if rewards:
        step = f.split('step')[-1].replace('.jsonl','')
        perfects = sum(1 for r in rewards if r == 1.0)
        print(f'    Step {step}: mean={sum(rewards)/len(rewards):.3f}, {perfects} perfect')
" 2>/dev/null | tee -a "$LOG_FILE"

        for val_file in ${latest_exp}val_data_step*.jsonl; do
            if [ -f "$val_file" ]; then
                python3 -c "
import json, sys
rewards = []
with open(sys.argv[1]) as f:
    for line in f:
        d = json.loads(line)
        r = d.get('reward', d.get('rewards',[None]))[0] if isinstance(d.get('rewards'),list) else d.get('reward',None)
        if r is not None: rewards.append(r)
perfects = sum(1 for r in rewards if r == 1.0)
step = sys.argv[1].split('step')[-1].replace('.jsonl','')
print(f'  VAL step {step}: mean={sum(rewards)/len(rewards):.3f}, {perfects} perfect, n={len(rewards)}')
" "$val_file" 2>/dev/null | tee -a "$LOG_FILE"
            fi
        done
    fi

    sleep 5
done

echo "" | tee -a "$LOG_FILE"
echo "=== Slurm multi-domain training finished at $(date) ===" | tee -a "$LOG_FILE"
echo "Final checkpoint: step $(ls -d ${RESULTS_DIR}/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1)" | tee -a "$LOG_FILE"

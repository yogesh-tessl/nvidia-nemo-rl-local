#!/bin/bash
#SBATCH --job-name=grpo-4b-smoke
#SBATCH --nodes=1
#SBATCH --nodelist=node-5
#SBATCH --gres=gpu:8
#SBATCH --partition=gpu
#SBATCH --time=0:30:00
#SBATCH --output=/workspace/yoshinari/slurm_smoke_%j.log
#SBATCH --error=/workspace/yoshinari/slurm_smoke_%j.err

# Slurm smoke test: run our proven 4B LoRA training for 3 steps via slurm
# This verifies slurm can launch training on this node before trying multi-node

echo "=== Slurm smoke test started at $(date) ==="
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=index,name --format=csv,noheader)"
echo "Job ID: $SLURM_JOB_ID"

cd /workspace/yoshinari/nvidia-nemo-rl

# Use our proven LoRA config for the quickest possible smoke test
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
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train_v3.jsonl \
    cluster.gpus_per_node=8 \
    grpo.max_num_steps=3 \
    checkpointing.checkpoint_dir=results/slurm-smoke-test

echo "=== Slurm smoke test finished at $(date) with exit code $? ==="

#!/bin/bash
#SBATCH --job-name=grpo-2node-smoke
#SBATCH --nodes=2
#SBATCH --nodelist=node-2,node-5
#SBATCH --gres=gpu:8
#SBATCH --partition=gpu
#SBATCH --time=0:30:00
#SBATCH --output=/workspace/yoshinari/slurm_2node_%j.log
#SBATCH --error=/workspace/yoshinari/slurm_2node_%j.err

# 2-node smoke test: 4B LoRA on node-2 + node-5
# Tests Ray multi-node cluster setup

set -euo pipefail

export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
export LD_LIBRARY_PATH=/workspace/yoshinari/nvidia-nemo-rl/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/.cache/huggingface
export HF_TOKEN=${HF_TOKEN}
export WANDB_API_KEY=${WANDB_API_KEY}
export RAY_TMPDIR=/workspace/yoshinari/tmp/ray
export RAY_ROTATION_MAX_BYTES=754974720
export RAY_ROTATION_BACKUP_COUNT=3

cd /workspace/yoshinari/nvidia-nemo-rl

# Get node list
NODELIST=$(scontrol show hostnames $SLURM_JOB_NODELIST)
HEAD_NODE=$(echo "$NODELIST" | head -1)
WORKER_NODES=$(echo "$NODELIST" | tail -n +2)
HEAD_IP=$(getent hosts $HEAD_NODE | awk '{print $1}')

echo "=== 2-Node Smoke Test ==="
echo "Head: $HEAD_NODE ($HEAD_IP)"
echo "Workers: $WORKER_NODES"
echo "Total GPUs: $((SLURM_JOB_NUM_NODES * 8))"

PORT=54514
RAY_ADDRESS="${HEAD_IP}:${PORT}"

# Start Ray head on this node (head)
if [ "$(hostname)" = "$HEAD_NODE" ]; then
    echo "Starting Ray head on $(hostname)..."
    .venv/bin/ray stop --force 2>/dev/null || true
    .venv/bin/ray start --head --port=$PORT --num-gpus=8 --block &
    RAY_HEAD_PID=$!
    sleep 10
    echo "Ray head started"
fi

# Start Ray workers on other nodes
for worker in $WORKER_NODES; do
    echo "Starting Ray worker on $worker..."
    srun --nodes=1 --nodelist=$worker --gres=gpu:8 --ntasks=1 --chdir=/workspace/yoshinari/nvidia-nemo-rl bash -c "
        export LD_LIBRARY_PATH=/workspace/yoshinari/nvidia-nemo-rl/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:\${LD_LIBRARY_PATH:-}
        .venv/bin/ray stop --force 2>/dev/null || true
        .venv/bin/ray start --address=$RAY_ADDRESS --num-gpus=8 --block
    " &
    sleep 5
done

# Wait for all workers to join
sleep 15
echo "=== Ray cluster status ==="
.venv/bin/ray status

# Run training
echo "=== Starting 4B LoRA smoke test (3 steps, 2 nodes) ==="
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog_multinode.yaml \
    cluster.gpus_per_node=8 \
    cluster.num_nodes=2 \
    grpo.max_num_steps=3 \
    checkpointing.checkpoint_dir=results/slurm-2node-smoke

echo "=== 2-Node smoke test finished with exit code $? ==="

# Cleanup
.venv/bin/ray stop --force 2>/dev/null

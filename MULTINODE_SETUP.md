# Multi-Node Training Setup

## Prerequisites per Node

Each node needs:
1. **Repo** cloned with submodules: `git clone --recursive <repo_url>`
2. **Venv**: `uv sync --extra vllm && uv pip install -e 3rdparty/Automodel-workspace/Automodel && uv pip install -e 3rdparty/Gym-workspace/Gym`
3. **Model weights** cached: `HF_HOME=/workspace/.cache/huggingface` with the model downloaded
4. **Gym overlay files** (custom app.py, configs, data) — these are local to the submodule and need manual sync

## Syncing Gym Overlay to Additional Nodes

From the head node:
```bash
# Create tarball of Gym overlay (app.py, configs, data, agents)
tar czf /tmp/gym_essential.tar.gz \
    --exclude='*.pyc' --exclude='__pycache__' --exclude='.venv' --exclude='cache' \
    3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/ \
    3rdparty/Gym-workspace/Gym/responses_api_agents/ \
    3rdparty/Gym-workspace/Gym/responses_api_models/ \
    3rdparty/Gym-workspace/Gym/nemo_gym/

# Pipe to worker node via srun
cat /tmp/gym_essential.tar.gz | srun --nodes=1 --nodelist=<worker_node> \
    --gres=gpu:0 --time=0:05:00 --chdir=/workspace/yoshinari/nvidia-nemo-rl \
    --input=all bash -c "cat > /tmp/gym.tar.gz && tar xzf /tmp/gym.tar.gz"
```

## Slurm Multi-Node Launch

```bash
sbatch slurm_2node_smoke.sh
```

The script:
1. Starts Ray head on the first allocated node
2. Starts Ray workers on additional nodes via `srun`
3. Waits for all workers to join the cluster
4. Runs training with `cluster.num_nodes=2`

## Config Changes for Multi-Node

Key differences from single-node config (`grpo_dialog_multinode.yaml`):
- Data paths use git-tracked locations (`patronus/scripts/envs/dialog/data/`) not submodule-local paths
- `cluster.num_nodes: 2` (set via CLI override)
- Checkpoint dir separate from single-node runs

## Environment Variables (set automatically by framework)

- `MASTER_ADDR` — discovered from Ray head
- `MASTER_PORT` — set by Ray
- `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `NODE_RANK` — set per worker

## GPU Check Before Running

Always check GPUs on worker nodes before launching:
```bash
srun --nodes=1 --nodelist=node-2 --gres=gpu:0 --time=0:01:00 --chdir=/tmp \
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

## Current Node Status

- **node-5**: Primary node (our usual training). Repo, venv, weights all set up.
- **node-2**: Worker node. Repo cloned, venv installed, 4B weights cached, Gym overlay synced. Ready for 2-node training.
- **node-4**: Occupied (persistent bash job using 2 GPUs + processes on all 8).
- **node-0, node-1, node-3**: Idle, not set up yet.

## Known Issues

1. `/workspace` is NOT shared across nodes — each has its own local disk
2. Gym overlay files (custom reward function, dialog agent, data) are local to the submodule working tree — need manual sync
3. `ray` binary is in `.venv/bin/ray`, not system PATH
4. `LD_LIBRARY_PATH` for nvjitlink must be set on all nodes
5. vLLM crashes after ~3-5 weight refits (same as single-node) — auto-restart needed

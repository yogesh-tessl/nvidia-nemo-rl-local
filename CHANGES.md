# Changes Made to Run GRPO Training on Bare-Metal CUDA 12.8

## Environment / Dependencies

| Change | Why |
|--------|-----|
| `git submodule update --init --recursive` | All submodules (Gym, Automodel, Megatron-LM, Megatron-Bridge) were empty |
| `uv sync --extra vllm` | Install vLLM in the main venv |
| `uv pip install -e 3rdparty/Automodel-workspace/Automodel` | `nemo_automodel` needed by DTensor policy workers |
| `uv pip install -e 3rdparty/Gym-workspace/Gym` | `nemo_gym` needed by NemoGym Ray actor |
| `uv pip install patronus/scripts/dependencies/patronus-nemo-gym-integrations` | Dialog environment integration |

## CUDA 12.8/12.9 Workarounds

| Change | Why |
|--------|-----|
| `LD_LIBRARY_PATH=.venv/.../nvidia/nvjitlink/lib:$LD_LIBRARY_PATH` | Force PyTorch to use its bundled 12.9 nvJitLink instead of system 12.8 |
| Commented out `deep_ep` in `pyproject.toml` | Can't compile against mismatched CUDA toolkit |
| `NEMO_RL_PY_EXECUTABLES_SYSTEM=1` | Skip per-worker venv builds that trigger CUDA compilation |
| Patched `ray_actor_environment_registry.py` -- DTensor, Automodel, NemoGym workers respect `USE_SYSTEM_EXECUTABLE` | The env var originally only covered vLLM/SGLang/MCore |
| Patched `nemo_automodel/model_utils.py` -- guard `.item()` on meta tensors | torch 2.10 + torchao version mismatch |

## Config Changes (`grpo_dialog.yaml`)

| Change | Why |
|--------|-----|
| `save_optimizer: true` added to checkpointing | Missing required key caused `KeyError` |
| `max_total_sequence_length: 8192` (from 4096) | Dialog prompts exceed 4096 tokens |
| `activation_checkpointing: true` | Reduce training memory |
| `colocated.enabled: false`, `gpus_per_node: 2` | Separate vLLM (2 GPU) from training (4 GPU) to avoid OOM |
| `gpu_memory_utilization: 0.9` | Dedicated vLLM GPUs can use more memory |
| `wandb_enabled: true`, run name `nvidia-car-sales-qwen3-4b` | Monitoring |
| Validation set changed to `car_sales_hard.jsonl` | Better eval signal |

## NeMo-Gym Config Changes (`patronus_dialog.yaml` in Gym overlay)

| Change | Why |
|--------|-----|
| Hardcoded `max_turns: 25` (was `${max_turns}`) | OmegaConf interpolation didn't resolve |
| Hardcoded OpenAI credentials (was `${user_base_url}` etc.) | Same interpolation issue |

## Data Changes

| Change | Why |
|--------|-----|
| Added `agent_ref` to all JSONL files (car_sales_*.jsonl, example.jsonl) | NeMo-Gym's `_post_subroutine` requires it to route tasks to the agent server |
| Created `car_sales_train.jsonl` (easy + medium, 118 tasks) | Train set |
| Created `car_sales_all.jsonl` (all difficulties, 194 tasks) | Combined set |

## Code Change

| Change | Why |
|--------|-----|
| Chunked `log_softmax` in `nemo_rl/distributed/model_utils.py` | Full `(1, 8192, 151936)` log_softmax allocated ~4.6GB, causing OOM. Now processes 512 positions at a time |

## Files Created

| File | Purpose |
|------|---------|
| `SETUP_LOG.md` | Documents setup steps taken |
| `CUDA_WORKAROUNDS.md` | Documents CUDA 12.8/12.9 workarounds |
| `CHANGES.md` | This file |
| `HOW_TO_RUN.md` (in patronus-nemo-gym-integrations) | Run instructions |
| `env.yaml` (in Gym submodule) | User model API config |

## Full Run Command

```bash
WANDB_API_KEY=<key> \
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train.jsonl \
    cluster.gpus_per_node=6
```

## GPU Layout

- GPUs 0-1: Reserved (in use by other processes)
- GPUs 2-3: vLLM generation (2 workers, 0.9 memory utilization)
- GPUs 4-7: FSDP training (4 workers, activation checkpointing enabled)

## Data Layout

- Train: `car_sales_train.jsonl` (118 tasks = 31 easy + 87 medium)
- Validation: `car_sales_hard.jsonl` (76 tasks)

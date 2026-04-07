# Bare Metal GRPO Dialog Training Guide

Run GRPO training on car sales dialog tasks without Docker, on machines with CUDA 12.8.

## Quick Start

```bash
# 1. Set your OpenAI API key (used for the simulated customer in dialog)
export OPENAI_API_KEY=sk-...

# 2. Run setup (one-time)
bash scripts/setup-bare-metal.sh

# 3. Login to wandb (optional, for monitoring)
.venv/bin/wandb login

# 4. Run training
bash scripts/run-bare-metal.sh --gpus 2,3,4,5,6,7
```

## Prerequisites

- NVIDIA GPU(s) with drivers installed (tested on 8x H100 80GB)
- `uv` installed ([https://astral.sh/uv](https://astral.sh/uv))
- `OPENAI_API_KEY` env var set (for the user model in dialog)
- Internet access (to download model weights from HuggingFace)

## What the Setup Script Does

`scripts/setup-bare-metal.sh` automates the following:

1. Initializes all git submodules (Gym, Automodel, Megatron-LM, Megatron-Bridge)
2. Installs Python dependencies via `uv sync --extra vllm`
3. Installs additional packages (`nemo_automodel`, `nemo_gym`, `patronus-nemo-gym-integrations`)
4. Applies the Automodel meta tensor patch (CUDA 12.8 compatibility)
5. Copies Patronus dialog overlay files into the Gym submodule
6. Writes NeMo-Gym config with hardcoded values (bypasses OmegaConf interpolation issues)
7. Creates `env.yaml` with API credentials
8. Adds `agent_ref` to all JSONL data files (required by NeMo-Gym routing)
9. Creates train/val data splits (easy+medium for train, hard for validation)

## Running Training

### Basic usage

```bash
bash scripts/run-bare-metal.sh --gpus 2,3,4,5,6,7
```

### Custom data

```bash
bash scripts/run-bare-metal.sh --gpus 4,5,6,7 --data car_sales_easy.jsonl
```

### With config overrides

```bash
bash scripts/run-bare-metal.sh --gpus 2,3,4,5,6,7 -- \
    grpo.num_prompts_per_step=8 \
    grpo.num_generations_per_prompt=2 \
    policy.optimizer.kwargs.lr=1e-5
```

### Full manual command

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train.jsonl \
    cluster.gpus_per_node=6
```

## GPU Layout

The training uses **non-colocated** mode: vLLM generation and policy training run on separate GPUs.

With 6 GPUs (default config):
- **2 GPUs** for vLLM generation workers (0.9 memory utilization)
- **4 GPUs** for FSDP training workers (activation checkpointing enabled)

The number of training GPUs must evenly divide the batch size (default 16). Valid configs:

| Total GPUs | vLLM GPUs | Training GPUs | Batch divisible? |
|------------|-----------|---------------|------------------|
| 6 | 2 | 4 | 16/4 = 4 |
| 5 | 1 | 4 | 16/4 = 4 |
| 8 | 4 | 4 | 16/4 = 4 |
| 3 | 1 | 2 | 16/2 = 8 |

To change the vLLM GPU count, edit `grpo_dialog.yaml`:
```yaml
colocated:
  enabled: false
  resources:
    gpus_per_node: 2  # number of vLLM GPUs
    num_nodes: 1
```

## Configuration

Main config: `patronus/scripts/envs/dialog/configs/grpo_dialog.yaml`

### Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `grpo.num_prompts_per_step` | 4 | Tasks sampled per training step |
| `grpo.num_generations_per_prompt` | 4 | Rollouts per task (total batch = 4x4 = 16) |
| `policy.model_name` | Qwen/Qwen3-4B-Instruct-2507 | Base model |
| `policy.max_total_sequence_length` | 16384 | Max sequence length |
| `policy.optimizer.kwargs.lr` | 5e-6 | Learning rate (constant) |
| `policy.precision` | bfloat16 | Training precision |
| `grpo.max_num_epochs` | 5 | Max epochs |
| `grpo.max_num_steps` | 10000 | Max training steps |
| `grpo.val_period` | 10 | Validate every N steps |
| `checkpointing.save_period` | 10 | Save checkpoint every N steps |
| `checkpointing.keep_top_k` | 3 | Keep best K checkpoints |

### Dialog Environment

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_turns` | 25 | Max user-assistant exchanges per dialog |
| `stop_token` | ###STOP### | Token that ends dialog early |
| User model | gpt-4o | OpenAI model simulating the customer |

## Data

### Available Datasets

Located in `3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/`:

| File | Tasks | Description |
|------|-------|-------------|
| `car_sales_easy.jsonl` | 31 | Easy difficulty |
| `car_sales_medium.jsonl` | 87 | Medium difficulty |
| `car_sales_hard.jsonl` | 76 | Hard difficulty |
| `car_sales_train.jsonl` | 118 | Easy + Medium (created by setup) |
| `car_sales_all.jsonl` | 194 | All difficulties (created by setup) |

### Token Distribution (training set)

| Range | Count | % |
|-------|-------|---|
| 4000-7000 | 52 | 44% |
| 7000-10000 | 29 | 25% |
| 10000-13000 | 37 | 31% |

Min: 4,930 | Median: 9,350 | Max: 12,617

This is why `max_total_sequence_length` must be at least 13000+ to use all tasks. The default 16384 provides headroom for generated tokens.

## Monitoring

### wandb

Enabled by default. Login first:
```bash
.venv/bin/wandb login
```

Config:
```yaml
wandb:
  project: "grpo-dialog"
  name: "nvidia-car-sales-qwen3-4b"
```

### Checkpoints

Saved to `results/grpo-dialog/step_N/`. Each checkpoint contains:
```
step_N/
  policy/
    weights/model/   # sharded safetensors
    tokenizer/       # tokenizer files
    optimizer/       # optimizer state
```

### Converting Checkpoints to HuggingFace Format

```bash
uv run python examples/converters/convert_dcp_to_hf.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    --dcp-ckpt-path results/grpo-dialog/step_N/policy/weights \
    --hf-ckpt-path results/grpo-dialog/step_N_hf
```

## CUDA 12.8 Workarounds

This setup includes workarounds for running with CUDA 12.8 toolkit when PyTorch targets CUDA 12.9. See `CUDA_WORKAROUNDS.md` for details.

Key environment variables set automatically by the run script:
- `LD_LIBRARY_PATH` — prioritizes pip-bundled nvJitLink over system version
- `NEMO_RL_PY_EXECUTABLES_SYSTEM=1` — skips per-worker venv builds

## Troubleshooting

### OOM during training
- Reduce `policy.max_total_sequence_length`
- Reduce `grpo.num_prompts_per_step` or `grpo.num_generations_per_prompt`
- Enable `policy.dtensor_cfg.cpu_offload: true`
- Enable LoRA: set `policy.dtensor_cfg.lora_cfg.enabled: true`

### "Interpolation key not found" errors
- The NeMo-Gym config uses `${variable}` interpolation that doesn't resolve in the NeMo-RL context
- Re-run `scripts/setup-bare-metal.sh` to regenerate the hardcoded config

### "No module named 'nemo_gym'" or 'nemo_automodel'
- Re-run the install steps: `uv pip install -e 3rdparty/Gym-workspace/Gym` etc.

### vLLM token length errors (8193 > 8192)
- Increase `policy.max_total_sequence_length` in the config
- Or filter tasks with prompts exceeding the limit

### Ray socket errors
- Kill leftover Ray processes: `pkill -9 -f raylet`
- Clean up: `rm -rf /tmp/ray/`
- Retry

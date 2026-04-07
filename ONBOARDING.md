# Onboarding: Setting Up GRPO Dialog Training from Scratch

Step-by-step guide for setting up and running GRPO training on Patronus Gym dialog tasks using NVIDIA NeMo-RL.

## Prerequisites

- Machine with NVIDIA GPU(s) (tested on 8x H100 80GB)
- NVIDIA drivers installed
- `uv` installed ([https://astral.sh/uv](https://astral.sh/uv))
- Git access to Patronus AI repos
- OpenAI API key (for the simulated customer model in dialog)
- wandb account (optional, for monitoring)

## Repository Overview

| Repo | Purpose |
|------|---------|
| [patronus-ai/nvidia-nemo-rl](https://github.com/patronus-ai/nvidia-nemo-rl) | Fork of NVIDIA NeMo-RL. GRPO training engine with Patronus-specific scripts and configs. |
| [patronus-ai/patronus-nemo-gym-integrations](https://github.com/patronus-ai/patronus-nemo-gym-integrations) | Integration adapters between Patronus Gym environments and NeMo-Gym. Contains dialog overlay files. |
| [NVIDIA-NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym) | NeMo-Gym (included as git submodule in nvidia-nemo-rl). Environment orchestration layer. |
| [NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel) | NeMo Automodel (included as git submodule). Model loading, FSDP sharding, LoRA. |

## Step 1: Clone the repo

```bash
git clone https://github.com/patronus-ai/nvidia-nemo-rl.git
cd nvidia-nemo-rl

# Use the bare-metal branch with all fixes applied
git checkout yoshinari/bare-metal-grpo-dialog
```

## Step 2: Initialize submodules

```bash
git submodule update --init --recursive
```

This clones:
- `3rdparty/Gym-workspace/Gym` — NeMo-Gym
- `3rdparty/Automodel-workspace/Automodel` — NeMo Automodel
- `3rdparty/Megatron-LM-workspace/Megatron-LM` — Megatron-LM
- `3rdparty/Megatron-Bridge-workspace/Megatron-Bridge` — Megatron Bridge

## Step 3: Install dependencies

```bash
# Create venv and install base + vLLM dependencies
uv sync --extra vllm

# Install additional packages needed for bare-metal (not pre-built in Docker)
uv pip install -e 3rdparty/Automodel-workspace/Automodel    # nemo_automodel
uv pip install -e 3rdparty/Gym-workspace/Gym                 # nemo_gym
uv pip install patronus/scripts/dependencies/patronus-nemo-gym-integrations  # dialog env

# For Nemotron Nano only — Mamba/hybrid model dependencies
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
    uv pip install mamba-ssm causal-conv1d
```

## Step 4: Apply patches (CUDA 12.8 only)

If your machine has CUDA 12.8 (not 12.9), apply these patches:

### Meta tensor patch for Automodel

```bash
# Fix Tensor.item() crash on meta tensors during model init
python3 -c "
path = '3rdparty/Automodel-workspace/Automodel/nemo_automodel/components/utils/model_utils.py'
content = open(path).read()
old = '''    if isinstance(local_sq_norm, torch.Tensor):
        local_sq_norm = local_sq_norm.item()'''
new = '''    if isinstance(local_sq_norm, torch.Tensor):
        if local_sq_norm.is_meta:
            local_sq_norm = 0.0
        else:
            local_sq_norm = local_sq_norm.item()'''
content = content.replace(old, new)
open(path, 'w').write(content)
print('Patched')
"
```

### Verify CUDA compatibility

```bash
# Check CUDA version
nvcc --version

# If CUDA 12.8, you need LD_LIBRARY_PATH for all commands:
export LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH}

# Test torch loads correctly
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Step 5: Copy overlay files into NeMo-Gym

```bash
NEMO_GYM=3rdparty/Gym-workspace/Gym
DEPS=patronus/scripts/dependencies

cp -r "$DEPS/resources_servers/patronus_dialog"          "$NEMO_GYM/resources_servers/"
cp -r "$DEPS/responses_api_agents/patronus_dialog_agent" "$NEMO_GYM/responses_api_agents/"
cp -r "$DEPS/patronus-nemo-gym-integrations"             "$NEMO_GYM/"
```

## Step 6: Configure NeMo-Gym dialog environment

The NeMo-Gym config uses OmegaConf interpolation variables that don't resolve in the NeMo-RL GRPO context. You need to hardcode values.

### Create/edit the dialog config

```bash
cat > $NEMO_GYM/resources_servers/patronus_dialog/configs/patronus_dialog.yaml << 'YAML'
patronus_dialog:
  resources_servers:
    patronus_dialog:
      entrypoint: app.py
      domain: agent
      verified: false

patronus_dialog_agent:
  responses_api_agents:
    patronus_dialog_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: patronus_dialog
      model_server:
        type: responses_api_models
        name: policy_model
      user_model_server:
        type: responses_api_models
        name: user_model
      max_turns: 25
      stop_token: "###STOP###"

user_model:
  responses_api_models:
    openai_model:
      entrypoint: app.py
      openai_base_url: https://api.openai.com/v1
      openai_api_key: YOUR_OPENAI_API_KEY
      openai_model: gpt-4o
YAML
```

Replace `YOUR_OPENAI_API_KEY` with your actual key.

### Create env.yaml

```bash
cat > $NEMO_GYM/env.yaml << YAML
user_base_url: https://api.openai.com/v1
user_api_key: YOUR_OPENAI_API_KEY
user_model_name: gpt-4o
max_turns: 25
YAML
```

## Step 7: Prepare training data

### Add agent_ref to JSONL data files

NeMo-Gym requires `agent_ref` in each data row to route tasks to the correct agent server.

```bash
python3 -c "
import json, glob
data_dir = '3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data'
for fpath in glob.glob(f'{data_dir}/*.jsonl'):
    lines = open(fpath).readlines()
    if not lines:
        continue
    first = json.loads(lines[0])
    if 'agent_ref' in first:
        continue
    with open(fpath, 'w') as f:
        for line in lines:
            row = json.loads(line)
            row['agent_ref'] = {'type': 'responses_api_agents', 'name': 'patronus_dialog_agent'}
            f.write(json.dumps(row) + '\n')
    print(f'Updated {len(lines)} rows: {fpath}')
"
```

### Create train/val splits

```bash
DATA_DIR=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data

# Option A: Train on all tasks, validate on all tasks
cp $DATA_DIR/car_sales_all.jsonl $DATA_DIR/car_sales_train.jsonl  # if it doesn't exist yet
# car_sales_all.jsonl = easy + medium + hard concatenated

# Option B: Train on easy+medium, validate on hard
cat $DATA_DIR/car_sales_easy.jsonl $DATA_DIR/car_sales_medium.jsonl > $DATA_DIR/car_sales_train.jsonl
# Validation: car_sales_hard.jsonl
```

## Step 8: Download Nemotron Nano reasoning parser (if using Nemotron)

```bash
wget -q https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/resolve/main/nano_v3_reasoning_parser.py
```

Note: The reasoning parser cannot be used during GRPO training (breaks contiguous token ID assertion). It's for standalone rollout collection only.

## Step 9: Configure training

Edit `patronus/scripts/envs/dialog/configs/grpo_dialog.yaml`.

Key settings to review:

```yaml
# Model selection
policy:
  model_name: "Qwen/Qwen3-4B-Instruct-2507"          # 4B dense model
  # model_name: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"  # 30B MoE (3B active)

# Sequence length — must be > max prompt token count (car sales tasks go up to ~13K tokens)
  max_total_sequence_length: 16384

# LoRA (recommended for large models like Nemotron Nano)
  dtensor_cfg:
    _v2: true
    activation_checkpointing: true
    lora_cfg:
      enabled: true               # Set to true for LoRA training
    # automodel_kwargs:
    #   force_hf: true             # Required for Nemotron Nano only

# GPU layout — non-colocated (separate vLLM and training GPUs)
  generation:
    vllm_cfg:
      gpu_memory_utilization: 0.9
      colocated:
        enabled: false
        resources:
          gpus_per_node: 2         # Number of vLLM GPUs
          num_nodes: 1

# Batch size — must be divisible by (total_gpus - vllm_gpus)
grpo:
  num_prompts_per_step: 4         # Tasks per step
  num_generations_per_prompt: 4   # Rollouts per task (group size)
  # train_global_batch_size = num_prompts_per_step * num_generations_per_prompt
  # Must be divisible by number of training GPUs

# Data paths
data:
  train:
    data_path: 3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train.jsonl
  validation:
    data_path: 3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_hard.jsonl

# Tool parsing
  generation:
    vllm_cfg:
      http_server_serving_chat_kwargs:
        enable_auto_tools: true
        # tool_parser: qwen3_coder     # Works but may cause issues with some models
        # reasoning_parser: nano_v3    # Disabled for GRPO: breaks contiguous token assertion

# Monitoring
logger:
  wandb_enabled: true
  wandb:
    project: "grpo-dialog"
    name: "my-run-name"

# Checkpointing
checkpointing:
  save_consolidated: true          # Saves HF-compatible checkpoints
  save_optimizer: true
```

### GPU layout reference

Batch size must be divisible by training GPU count:

| Total GPUs | vLLM | Training | Valid batch sizes |
|------------|------|----------|-------------------|
| 4 | 2 | 2 | 2, 4, 6, 8, ... |
| 6 | 2 | 4 | 4, 8, 12, 16, ... |
| 8 | 2 | 6 | 6, 12, 18, ... |

### Model-specific notes

**Qwen3-4B** (recommended for getting started):
- Works with full fine-tuning or LoRA
- 4 training GPUs sufficient
- `_v2: true` works out of the box

**Nemotron Nano 30B**:
- Requires LoRA (too large for full fine-tuning)
- Requires `force_hf: true` in `automodel_kwargs`
- Requires `mamba-ssm` and `causal-conv1d` installed
- Needs 6+ training GPUs
- Tool parser `qwen3_coder` works; reasoning parser breaks GRPO

## Step 10: Login to services

```bash
# wandb (for monitoring)
.venv/bin/wandb login

# HuggingFace (for model download and checkpoint upload)
# Set HF_TOKEN env var or login:
export HF_TOKEN=hf_...
```

## Step 11: Run training

### Using the run script

```bash
bash scripts/run-bare-metal.sh --gpus 2,3,4,5,6,7
```

### Manual command

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train.jsonl \
    cluster.gpus_per_node=6
```

### Smoke test (1 step)

```bash
# Add these overrides for a quick test:
grpo.max_num_steps=1 grpo.max_num_epochs=1 checkpointing.save_period=1
```

### Key environment variables

| Variable | Purpose |
|----------|---------|
| `CUDA_VISIBLE_DEVICES` | Which GPUs to use |
| `NEMO_RL_PY_EXECUTABLES_SYSTEM=1` | Skip per-worker venv builds (required for bare-metal CUDA 12.8) |
| `LD_LIBRARY_PATH=...nvjitlink/lib:$LD_LIBRARY_PATH` | Fix CUDA 12.8/12.9 symbol mismatch |
| `WANDB_API_KEY` | wandb authentication |
| `HF_TOKEN` | HuggingFace authentication |

## Step 12: Monitor training

### wandb

Visit the wandb URL printed at startup. Metrics tracked:
- `train/reward` — mean reward per step
- `train/loss` — GRPO policy loss
- `validation/accuracy` — mean reward on validation set
- `train/mean_gen_tokens_per_sample` — generation length
- Full dialog trajectories logged as Tables

### Checkpoints

Saved to `results/grpo-dialog/step_N/`:
```
step_N/
  config.yaml              # Full training config
  training_info.json        # Metrics at this step
  policy/
    weights/model/
      consolidated/         # HF-compatible model (if save_consolidated: true)
      shard-*.safetensors   # FSDP shards
    tokenizer/
    optimizer/
```

### GPU monitoring

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
```

## Step 13: Upload checkpoint to HuggingFace

```bash
bash scripts/upload-checkpoint-to-hf.sh \
    --checkpoint results/grpo-dialog/step_N \
    --repo PatronusAI/your-model-name \
    --hf-token hf_... \
    --wandb-url https://wandb.ai/patronusai/grpo-dialog/runs/xxxxx
```

This uploads the consolidated model, tokenizer, training config, metrics, and generates a model card with wandb badge.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `undefined symbol: __nvJitLinkGetErrorLogSize_12_9` | Set `LD_LIBRARY_PATH` (CUDA 12.8/12.9 mismatch) |
| `deep_ep` compilation failure | Comment out in `pyproject.toml`, not needed for dense models |
| `Tensor.item() cannot be called on meta tensors` | Apply the Automodel meta tensor patch |
| `No module named 'nemo_gym'` | `uv pip install -e 3rdparty/Gym-workspace/Gym` |
| `No module named 'nemo_automodel'` | `uv pip install -e 3rdparty/Automodel-workspace/Automodel` |
| `No module named 'mamba_ssm'` | `uv pip install mamba-ssm` (with LD_LIBRARY_PATH) |
| `Interpolation key 'xxx' not found` | Hardcode values in `patronus_dialog.yaml` |
| `KeyError: 'agent_ref'` | Run the agent_ref injection script on JSONL data |
| `Batch size not divisible by shards` | Adjust `num_prompts_per_step` so batch divides evenly by training GPUs |
| `CUDA out of memory` during training | Enable activation checkpointing, reduce seq length, use LoRA, or add more GPUs |
| `CUDA out of memory` during log_softmax | Already patched with chunked log_softmax in `model_utils.py` |
| Token length > max_model_len | Increase `max_total_sequence_length` or filter long prompts |
| `Non-contiguous messages` assertion | Disable reasoning parser (strips think tokens) |
| `'NemotronHForCausalLM' has no attribute 'backbone'` | Set `automodel_kwargs.force_hf: true` |
| Ray socket errors | `pkill -9 -f raylet; rm -rf /tmp/ray/` |
| `save_optimizer` KeyError | Add `save_optimizer: true` to checkpointing config |

## File Reference

| File | Purpose |
|------|---------|
| `patronus/scripts/envs/dialog/configs/grpo_dialog.yaml` | Main training config |
| `patronus/scripts/envs/dialog/run_grpo_dialog.py` | Training entry point |
| `3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/configs/patronus_dialog.yaml` | NeMo-Gym dialog environment config |
| `3rdparty/Gym-workspace/Gym/env.yaml` | API keys for NeMo-Gym |
| `patronus/scripts/dependencies/responses_api_models/vllm_model/configs/vllm_model_for_training.yaml` | vLLM model server config |
| `nemo_rl/distributed/ray_actor_environment_registry.py` | Ray worker Python environment mapping |
| `nemo_rl/distributed/model_utils.py` | Chunked log_softmax patch |
| `scripts/setup-bare-metal.sh` | Automated setup script |
| `scripts/run-bare-metal.sh` | Training launcher |
| `scripts/upload-checkpoint-to-hf.sh` | Checkpoint upload to HuggingFace |
| `CHANGES.md` | All changes made to run on bare metal |
| `CUDA_WORKAROUNDS.md` | CUDA 12.8 vs 12.9 workaround details |
| `BARE_METAL_GUIDE.md` | Full training guide |

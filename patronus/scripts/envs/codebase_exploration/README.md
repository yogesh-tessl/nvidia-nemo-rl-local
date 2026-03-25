# Codebase Exploration GRPO Training

GRPO training for the codebase-exploration environment using NeMo-Gym + Patronus MCP integration.

## Prerequisites

1. **Docker image** from ECR: `395512255123.dkr.ecr.us-east-1.amazonaws.com/rl/gym-codebase-exploration:latest` (or build locally as `gym-codebase-exploration:latest` and update `patronus_mcp_agent.yaml`). ECR requires authentication: `aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 395512255123.dkr.ecr.us-east-1.amazonaws.com`
2. **Task JSONL** files are included in `dependencies/resources_servers/patronus_mcp_agent/data/`

## Gym Workspace Setup

The GRPO config references NeMo-Gym server configs via `env.nemo_gym.config_paths`. These configs and their implementation files must exist in the Gym workspace (`3rdparty/Gym-workspace/Gym/`).

All required dependencies are bundled in the `dependencies/` directory alongside this README. Copy them into the Gym workspace before running:

```bash
cd /path/to/nvidia-nemo-rl

NEMO_GYM=3rdparty/Gym-workspace/Gym
DEPS=patronus/scripts/envs/codebase_exploration/dependencies

# Copy server directories and integrations package into the Gym workspace
cp -r "$DEPS/resources_servers/patronus_mcp_agent"  "$NEMO_GYM/resources_servers/"
cp -r "$DEPS/responses_api_agents/patronus_mcp_agent" "$NEMO_GYM/responses_api_agents/"
cp -r "$DEPS/responses_api_models/vllm_model"       "$NEMO_GYM/responses_api_models/"
cp -r "$DEPS/patronus-nemo-gym-integrations"         "$NEMO_GYM/"
```

**Note**: `responses_api_models/vllm_model` likely already exists in the Gym workspace — the copy will update it with the bundled version (which includes `vllm_model_for_training.yaml`).

### What gets copied and why

| Directory | Purpose | Why it's needed |
|-----------|---------|----------------|
| `resources_servers/patronus_mcp_agent/` | Config YAML, placeholder server, task data files | `config_paths[1]` resolves here; task JSONL lives in `data/` |
| `responses_api_agents/patronus_mcp_agent/` | Agent server that dispatches Docker containers via Ray | `patronus_mcp_simple_agent.entrypoint: app.py` resolves here |
| `responses_api_models/vllm_model/` | vLLM model server config for training | `config_paths[0]` resolves here (defines `policy_model`) |
| `patronus-nemo-gym-integrations/` | Vendored Python package | Agent's `requirements.txt` uses relative path `../../patronus-nemo-gym-integrations` |

### Config dependency chain

The GRPO config has `env.nemo_gym.config_paths` with two entries. Both are resolved relative to the Gym workspace root:

```
config_paths[0]: responses_api_models/vllm_model/configs/vllm_model_for_training.yaml
  └── defines: policy_model (vLLM model server)

config_paths[1]: resources_servers/patronus_mcp_agent/configs/patronus_mcp_agent.yaml
  ├── defines: patronus_mcp_agent_resources_server
  │   └── needs: resources_servers/patronus_mcp_agent/app.py
  └── defines: patronus_mcp_simple_agent
      ├── references: policy_model (from config_paths[0])
      └── needs: responses_api_agents/patronus_mcp_agent/app.py
```

Both server blocks are defined in a single YAML file — no additional `config_paths` entry is needed.

### Docker image and Dockerfile

The `patronus/Dockerfile` already copies `patronus/scripts/` as the final layer, so the `dependencies/` directory (including the vendored `patronus-nemo-gym-integrations` package) is included in the Docker image automatically. **No Dockerfile or GitHub Actions workflow changes are needed.**

### Automated setup via `run-training.sh`

When using the training wrapper with `--algorithm grpo_codebase_exploration`, the Gym workspace setup (`cp -r` commands) and `patronus-nemo-gym-integrations[mcp]` installation are handled automatically. No manual steps needed.

The manual `cp -r` commands above are only required for **local development** outside the training wrapper (e.g., running `run_grpo_codebase_exploration.py` directly). In that case, also install the vendored package manually:

```bash
uv pip install "patronus/scripts/envs/codebase_exploration/dependencies/patronus-nemo-gym-integrations[mcp]"
```

## How it works

Unlike native environments (wordle), codebase-exploration runs inside Docker containers communicating via MCP over stdio. NeMo-Gym orchestrates the full episode:

1. NeMo RL samples task prompts from `NemoGymDataset`
2. vLLM generates model responses (exposed via OpenAI-compatible HTTP)
3. NeMo-Gym's Patronus MCP agent spawns a Docker container per task
4. The container provides tools (bash, read, list_dir) via MCP — up to **40 turns** per episode
5. The agent loop drives multi-turn tool calls until the model finishes or hits max turns
6. The container's `run_reward()` scores the trajectory
7. The scalar reward flows back to NeMo RL for GRPO policy updates

**The model weights are updated every training step.** Policy → refit to vLLM → generate → reward → GRPO loss → gradient update → repeat.

## Running

```bash
cd /path/to/nvidia-nemo-rl

# 1. Copy dependencies into Gym workspace (one-time setup)
NEMO_GYM=3rdparty/Gym-workspace/Gym
DEPS=patronus/scripts/envs/codebase_exploration/dependencies
cp -r "$DEPS/resources_servers/patronus_mcp_agent"  "$NEMO_GYM/resources_servers/"
cp -r "$DEPS/responses_api_agents/patronus_mcp_agent" "$NEMO_GYM/responses_api_agents/"
cp -r "$DEPS/responses_api_models/vllm_model"       "$NEMO_GYM/responses_api_models/"
cp -r "$DEPS/patronus-nemo-gym-integrations"         "$NEMO_GYM/"

# 2. Run GRPO training (full fine-tuning)
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python \
    patronus/scripts/envs/codebase_exploration/run_grpo_codebase_exploration.py \
    --config patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration.yaml

# Or: LoRA fine-tuning, single GPU (lower memory)
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python \
    patronus/scripts/envs/codebase_exploration/run_grpo_codebase_exploration.py \
    --config patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration_lora_1gpu.yaml

# Or: LoRA fine-tuning, multi-GPU (2+ GPUs, enables CPU offloading)
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python \
    patronus/scripts/envs/codebase_exploration/run_grpo_codebase_exploration.py \
    --config patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration_lora_multigpu.yaml
```

## Config variants

| Config | GPUs | LoRA | `cpu_offload` | Notes |
|--------|------|------|--------------|-------|
| `grpo_codebase_exploration.yaml` | 1 | No | No | Full fine-tuning baseline |
| `grpo_codebase_exploration_lora_1gpu.yaml` | 1 | Yes | No | Single-GPU LoRA (safe default) |
| `grpo_codebase_exploration_lora_multigpu.yaml` | 2+ | Yes | Yes | Multi-GPU LoRA with FSDP2 CPU offloading |

**Important**: `cpu_offload: true` requires 2+ GPUs. AutoModel/FSDP2 raises `NotImplementedError` on single GPU. See `patronus/documentation/bugs/cpu-offload-single-gpu-automodel.md` for details.

## Config reference

| Field | Base | LoRA | LoRA Multi-GPU | Notes |
|-------|------|------|----------------|-------|
| `grpo.num_prompts_per_step` | 4 | 4 | 4 | Each spawns Docker containers |
| `grpo.num_generations_per_prompt` | 4 | 4 | 4 | 16 total rollouts per step |
| `grpo.max_num_epochs` | 5 | 5 | 5 | Maximum training epochs |
| `grpo.max_rollout_turns` | 1 | 1 | 1 | NeMo-Gym handles turns internally |
| Agent `max_turns` | 40 | 40 | 40 | Max tool-call turns per episode (in `patronus_mcp_agent.yaml`) |
| `policy.model_name` | Qwen 1.5B | Qwen 1.5B | Qwen 1.5B | Change to target model |
| `policy.max_total_sequence_length` | 4096 | 4096 | 4096 | Increase for production |
| `dtensor_cfg.lora_cfg.enabled` | false | true | true | LoRA reduces memory |
| `dtensor_cfg.cpu_offload` | false | false | true | Requires 2+ GPUs |
| `dtensor_cfg.sequence_parallel` | false | false | true | Requires TP > 1 to have effect |
| `cluster.gpus_per_node` | 1 | 1 | 2 | Multi-GPU needs 2+ |
| `data.train` | 20 tasks | 20 tasks | 20 tasks | Zero overlap with validation |
| `data.validation` | 5 tasks | 5 tasks | 5 tasks | Zero overlap with training |

## Example data files

### `data/example_gym_rollouts.jsonl`

**For inspection only -- NOT usable as GRPO training input.** These rollouts contain Responses API agent-level output (function_call, function_call_output, message items) but lack `generation_token_ids`, `prompt_token_ids`, and `generation_log_probs` that NeMo RL requires. Passing them to `_postprocess_nemo_gym_to_nemo_rl_result()` would raise `ValueError("NeMo Gym returned a result with no generation data")`.

Use these files to inspect agent behavior, reward structure (precision/recall/F2/penalty), and debug environment setup.

To collect rollouts suitable for offline GRPO training, set `env.nemo_gym.is_trajectory_collection: true` in the config and run via `run_grpo_codebase_exploration.py`. This runs the full vLLM + NeMo-Gym pipeline, which injects the required tokenized data into each assistant turn.

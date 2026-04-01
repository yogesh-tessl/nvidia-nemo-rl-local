# GRPO Training: Codebase Exploration Environment

> **Status: DISABLED** — EKS nodes use containerd (no Docker daemon), and KFP v2 blocks privileged containers, so MCP sandbox containers cannot be spawned from within the training pod. The `grpo_codebase_exploration` algorithm is commented out in `run-training.sh`. This environment is available for **local development only** (requires Docker daemon on the host).

This document explains how GRPO training works with the codebase-exploration environment, which uses Docker containers + MCP tool calling via the Patronus MCP agent. It covers the architecture, data format, reward flow, and how the model gets updated.

**Related docs**: [Custom Environments](grpo-custom-environments.md) | [Wordle Walkthrough](grpo-wordle-walkthrough.md) | [GRPO Parameters](grpo-parameters.md)

## Gym Workspace Setup

The GRPO config references NeMo-Gym server configs via `env.nemo_gym.config_paths`. These must exist in the Gym workspace at `3rdparty/Gym-workspace/Gym/`.

All required dependencies are bundled in `patronus/scripts/envs/codebase_exploration/dependencies/`. Copy them into the Gym workspace before running:

```bash
cd /path/to/nvidia-nemo-rl

NEMO_GYM=3rdparty/Gym-workspace/Gym
DEPS=patronus/scripts/envs/codebase_exploration/dependencies

cp -r "$DEPS/resources_servers/patronus_mcp_agent"    "$NEMO_GYM/resources_servers/"
cp -r "$DEPS/responses_api_agents/patronus_mcp_agent" "$NEMO_GYM/responses_api_agents/"
cp -r "$DEPS/responses_api_models/vllm_model"         "$NEMO_GYM/responses_api_models/"
cp -r "$DEPS/patronus-nemo-gym-integrations"           "$NEMO_GYM/"
```

**All four directories are required:**

| Directory | Purpose |
|-----------|---------|
| `resources_servers/patronus_mcp_agent/` | Config YAML, placeholder server, task data (train: 20, val: 5 tasks — zero overlap) |
| `responses_api_agents/patronus_mcp_agent/` | Agent server that dispatches Docker containers via Ray |
| `responses_api_models/vllm_model/` | vLLM model server config (defines `policy_model` referenced by the agent) |
| `patronus-nemo-gym-integrations/` | Vendored Python package (agent's `requirements.txt` uses relative path `../../patronus-nemo-gym-integrations`) |

The config YAML (`patronus_mcp_agent.yaml`) defines two server blocks in a single file — the resources server (placeholder) and the agent server (dispatches Docker containers). Each block's `entrypoint: app.py` resolves relative to its server type directory. No additional `config_paths` entry is needed because both blocks are in the same YAML.

**Config dependency chain:**
- `config_paths[0]`: `vllm_model_for_training.yaml` defines `policy_model` (vLLM model server)
- `config_paths[1]`: `patronus_mcp_agent.yaml` defines `patronus_mcp_agent_resources_server` + `patronus_mcp_simple_agent` (references `policy_model` from [0])

**Docker image:** The gym sandbox image is hosted on ECR at `395512255123.dkr.ecr.us-east-1.amazonaws.com/rl/gym-codebase-exploration:latest`. Training nodes need ECR pull access (`aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 395512255123.dkr.ecr.us-east-1.amazonaws.com`). The `patronus/Dockerfile` copies `patronus/scripts/` as its final layer, so the `dependencies/` directory (including the vendored `patronus-nemo-gym-integrations` package) is included automatically. No Dockerfile or GitHub Actions workflow changes are needed.

**Automated setup via `run-training.sh`:** When the `grpo_codebase_exploration` algorithm was active in `run-training.sh`, the Gym workspace setup and `patronus-nemo-gym-integrations` installation were handled automatically. Since this algorithm is currently **disabled** (see status notice above), the manual `cp -r` steps are required for local development.

## Architecture: How it Differs from Wordle

The wordle environment is a simple text-in/reward-out function: the model generates `<guess>` tags, the environment parses them and returns a reward. No tools, no containers, no HTTP.

Codebase-exploration is fundamentally different. The model needs to explore real code repositories using shell commands, file reads, and directory listings. This requires:

- **Docker containers** running an MCP server with tools (bash, read, list_dir, etc.)
- **Multi-turn tool calling** where the model generates function calls, the container executes them, and results feed back
- **NeMo-Gym** as the orchestration layer between vLLM and the containers

```
┌─────────────────────┐    refit weights     ┌─────────────────────┐
│       POLICY        │ ──────────────────>  │   GENERATION ENGINE │
│  (training weights) │                      │     (vLLM + HTTP)   │
│      on GPU         │                      │      on GPU         │
│                     │  <──────────────────  │                     │
│  gradient updates   │    loss / logprobs    │  OpenAI-compatible  │
└─────────────────────┘                      └─────────┬───────────┘
                                                       │ HTTP API
                                              ┌────────▼──────────┐
                                              │     NeMo-Gym      │
                                              │  Patronus MCP     │
                                              │  Agent Server     │
                                              └────────┬──────────┘
                                                       │ Ray dispatch
                                              ┌────────▼──────────┐
                                              │  Docker Container  │
                                              │  MCP Server        │
                                              │  (bash, read, ...) │
                                              │  + run_reward()    │
                                              └───────────────────┘
```

**Key difference from wordle**: In wordle, NeMo RL directly calls `env.step()` and manages multi-turn rollouts. In codebase-exploration, NeMo RL delegates the entire rollout to NeMo-Gym via `run_async_nemo_gym_rollout()`. NeMo-Gym handles multi-turn tool calling internally and returns the final reward. NeMo RL sees `max_rollout_turns: 1` because from its perspective, each task is a single NeMo-Gym call.

## Does the Model Get Updated?

**Yes.** The GRPO training loop is identical regardless of environment type:

1. **Sample** task prompts from `NemoGymDataset`
2. **Refit** latest policy weights to vLLM
3. **Generate** `num_generations_per_prompt` rollouts per prompt (vLLM → NeMo-Gym → Docker → tools → reward)
4. **Compute advantages** using group-relative baseline (compare rollouts within each prompt group)
5. **Compute GRPO loss** with clipped importance sampling + optional KL penalty
6. **Update policy weights** via optimizer step
7. **Repeat** from step 1

The policy checkpoint improves over training. Checkpoints are saved to `checkpointing.checkpoint_dir`.

## Data Format

GRPO training uses **task input JSONL** (prompts + ground truth), NOT collected rollout outputs.

Each line wraps a `TaskDefinition` object:

```json
{
  "responses_create_params": {"input": []},
  "task_data": {
    "id": "RL-001-grpo-train-sink-paths",
    "task": {
      "prompt": "Trace through the code starting from grpo_train and map out every security-sensitive sink...",
      "hint": null,
      "task_type": "paths"
    },
    "file_placements": [
      {"source": "repos/RL/repo.c4a47a0.tar.gz", "target": "/workdir/RL", "unpack": true}
    ],
    "available_tools": ["bash", "read", "list_dir"],
    "ground_truth": {
      "paths": [
        {"path": [{"name": "grpo_train", "module": "nemo_rl.algorithms.grpo", ...}, ...], "source": "graph"},
        ...
      ]
    },
    "rewards": [...],
    "metadata": {"generation_config": {...}, "repo": {...}}
  }
}
```

- `responses_create_params.input` is `[]` — prompts come from the container's `setup_task`
- `task_data` is the full `TaskDefinition` passed to the MCP server's `setup_task` tool
- `ground_truth` contains the expected answers for reward computation
- `file_placements` specifies repository archives mounted in the container

These files are generated from `patronus-gym/envs/gym-codebase-exploration/task_data/tasks.json`.

## Reward Flow

The reward the model trains on follows this path:

```
Container run_reward()
  → PGymReward(score=0.427, subrewards=[...], explanation=...)
    → Runner result dict: {"reward": 0.427, "reward_raw": {...}}
      → PatronusMCPVerifyResponse(reward=0.427, reward_payload={...})
        → NeMo RL full_result["reward"] = 0.427
          → total_reward tensor for GRPO loss
```

1. The container's `run_reward()` evaluates the agent's trajectory against `ground_truth` and returns a `PGymReward` with a scalar `score`
2. The runner (`run_pgym_mcp_env`) returns `{"reward": score, "reward_raw": full_PGymReward_dict}`
3. The NeMo-Gym agent packs this into `PatronusMCPVerifyResponse.reward` (float) and `reward_payload` (dict)
4. NeMo RL stores the full response as `full_result` and accesses `full_result["reward"]` for training
5. GRPO uses this scalar to compute group-relative advantages

The `reward_payload` (containing subrewards, explanation, success flag) is **logged but not used for training**. Only the scalar `reward` float drives policy updates.

## Running

### Option 1: Direct GRPO training

```bash
cd /path/to/nvidia-nemo-rl

RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python patronus/scripts/envs/codebase_exploration/run_grpo_codebase_exploration.py \
    --config patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration.yaml
```

### Option 2: Via run-training.sh wrapper (currently disabled)

The `grpo_codebase_exploration` algorithm is commented out in `run-training.sh` due to the EKS containerd limitation. To re-enable for local development, uncomment the relevant case block in `patronus/scripts/run-training.sh`.

```bash
# Currently disabled — uncomment in run-training.sh first:
patronus/scripts/run-training.sh \
    --algorithm grpo_codebase_exploration \
    --config patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration.yaml \
    --checkpoint-dir /tmp/checkpoints \
    --log-dir /tmp/logs
```

### Option 3: Trajectory collection only (no training)

Set `env.nemo_gym.is_trajectory_collection: true` in the config to collect rollouts without updating the model. Useful for evaluation.

## Config Highlights

The config at `patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration.yaml` is based on the workplace-assistant example with these key adaptations:

| Setting | Value | Why |
|---------|-------|-----|
| `grpo.num_prompts_per_step` | 8 | Conservative for single-GPU dev; increase for production |
| `grpo.num_generations_per_prompt` | 4 | Each spawns a Docker container; tune to available resources |
| `grpo.max_rollout_turns` | 1 | NeMo-Gym handles multi-turn internally |
| `policy.max_total_sequence_length` | 8192 | Codebase tasks produce long tool-call trajectories |
| `policy.generation.vllm_cfg.expose_http_server` | true | Required for NeMo-Gym to call vLLM |
| `env.should_use_nemo_gym` | true | Enables NeMo-Gym rollout path |
| `env.nemo_gym.config_paths` | Patronus MCP agent configs | Points to resource + agent server YAMLs |
| `data.default.dataset_name` | `NemoGymDataset` | Loads raw task lines as `extra_env_info` |
| `data.default.processor` | `nemo_gym_data_processor` | Parses JSON string at batch time |

## Scaling

For multi-GPU / multi-node training, adjust:

- `cluster.gpus_per_node` and `cluster.num_nodes`
- `grpo.num_prompts_per_step` (scale with GPU count)
- `policy.generation.vllm_cfg.tensor_parallel_size` (for larger models)
- `policy.generation.colocated.enabled: false` with dedicated generation resources for large-scale runs
- Patronus MCP agent `concurrency` in the NeMo-Gym config (controls max parallel Docker containers)

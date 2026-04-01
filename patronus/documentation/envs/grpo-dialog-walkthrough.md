# GRPO Training: Dialog Environment

This document explains how GRPO training works with the Dialog environment, which uses a dual-agent pattern where the policy model acts as the assistant and a separate user model acts as the environment. Multi-turn conversations with tool calling are orchestrated by the dialog agent through gym-dialog-core Python environments via NeMo-Gym.

**Related docs**: [Wordle Walkthrough](grpo-wordle-walkthrough.md) | [Codebase Exploration](grpo-codebase-exploration.md) | [Custom Environments](../grpo/grpo-custom-environments.md) | [GRPO Parameters](../grpo/grpo-parameters.md)

## Architecture Overview

The Dialog environment sits between Wordle (simple text-in/reward-out) and codebase exploration (Docker containers + MCP) in complexity. Like codebase exploration, it uses NeMo-Gym to orchestrate multi-turn rollouts. Unlike codebase exploration, it does **not** require Docker containers — the dialog environments run as Python processes within the NeMo-Gym server stack.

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
                                              │  Dialog Agent      │
                                              │  (dual-control)    │
                                              └───┬────────────┬───┘
                                                  │            │
                                         ┌────────▼──┐  ┌─────▼──────────┐
                                         │ User Model │  │ Resource Server │
                                         │ (env)      │  │ (gym-dialog-   │
                                         │ OpenAI API │  │  core tools)   │
                                         └────────────┘  └────────────────┘
```

### Components

**Policy (training target)** — The model being trained. Generates assistant responses. Its weights are updated by GRPO after each training step, then refitted to vLLM.

**Generation Engine (vLLM + HTTP)** — Serves the policy model via an OpenAI-compatible HTTP endpoint. NeMo-Gym calls this to generate assistant responses with tool calling support (`enable_auto_tools: true`).

**Dialog Agent** — A NeMo-Gym responses API agent (`patronus_dialog_agent`) that implements the dual-control turn loop: alternates between calling the user model (environment) and the assistant/policy model (training target). Only the policy model's token IDs are tracked for training.

**User Model (environment)** — A separate LLM that simulates the customer/user role. Configured via `user_model_server` in the NeMo-Gym config. Can be any OpenAI-compatible endpoint (external API, another vLLM instance, etc.).

**Resource Server (gym-dialog-core)** — A NeMo-Gym resources server (`patronus_dialog`) that wraps gym-dialog-core Python environments. Provides:
- `/seed_session`: Initialize environment from task data, return system prompts + available tools
- `/tool_call`: Execute environment tools (lookup customer info, check inventory, etc.)
- `/verify`: Run reward functions and return aggregated scalar reward

### How It Differs from Wordle

| Aspect | Wordle | Dialog |
|--------|--------|--------|
| Orchestration | NeMo RL's `run_multi_turn_rollout()` | NeMo-Gym's dialog agent |
| Environment | CPU Ray actor, text parsing | gym-dialog-core Python environments |
| Tools | Tag parsing (`<guess>`) | Native OpenAI tool calling |
| User simulation | Static prompts from dataset | Separate LLM (user model) |
| Turn control | `max_rollout_turns` in GRPO config | `max_turns` in agent config (default: 50) |
| Reward | Game score table | gym-dialog-core reward functions |
| Docker required | No | No |
| `grpo.max_rollout_turns` | 6 (one per guess) | 1 (NeMo-Gym handles multi-turn internally) |

### How It Differs from Codebase Exploration

| Aspect | Codebase Exploration | Dialog |
|--------|---------------------|--------|
| Status | **DISABLED** (EKS containerd limitation) | **Active** |
| Sandbox | Docker containers with MCP server | Python processes (no Docker) |
| Tools | bash, read, list_dir via MCP | Domain-specific tools via gym-dialog-core |
| User interaction | Single-agent (model explores alone) | Dual-agent (model converses with user model) |
| Reward source | Container's `run_reward()` | Resource server's `/verify` endpoint |

## NeMo-Gym Dependency Setup

The GRPO config references NeMo-Gym server configs via `env.nemo_gym.config_paths`. These must exist in the Gym workspace at `3rdparty/Gym-workspace/Gym/`.

Dependencies are bundled in `patronus/scripts/dependencies/`. Copy them into the Gym workspace before running:

```bash
cd /path/to/nvidia-nemo-rl

NEMO_GYM=3rdparty/Gym-workspace/Gym
DEPS=patronus/scripts/dependencies

cp -r "$DEPS/resources_servers/patronus_dialog"          "$NEMO_GYM/resources_servers/"
cp -r "$DEPS/responses_api_agents/patronus_dialog_agent" "$NEMO_GYM/responses_api_agents/"
cp -r "$DEPS/patronus-nemo-gym-integrations"              "$NEMO_GYM/"

uv pip install "$DEPS/patronus-nemo-gym-integrations"
```

**Three directories are required:**

| Directory | Purpose |
|-----------|---------|
| `resources_servers/patronus_dialog/` | Config YAML, gym-dialog-core environment wrapper, task data (JSONL files for multiple domains and difficulty levels) |
| `responses_api_agents/patronus_dialog_agent/` | Dual-control dialog agent that alternates between user model and policy model |
| `patronus-nemo-gym-integrations/` | Vendored Python package (agent's `requirements.txt` uses relative path) |

**Config dependency chain:**
- `config_paths[0]`: `vllm_model_for_training.yaml` defines `policy_model` (vLLM model server)
- `config_paths[1]`: `patronus_dialog.yaml` defines `patronus_dialog` resource server + `patronus_dialog_agent` + `user_model` (references `policy_model` from [0])

**Automated setup via `run-training.sh`:** When using `--algorithm grpo_dialog`, the Gym workspace setup and package installation are handled automatically — no manual `cp -r` needed.

## Data Format

Dialog tasks use **TaskDefinition JSONL** with domain, description, and user scenario:

```json
{
  "responses_create_params": {"input": []},
  "task_data": {
    "task_id": "carsales-260325-0650-pre_delivery_document_checklist",
    "domain": "car_sales",
    "description": {
      "purpose": "Assess whether the assistant can provide accurate delivery document requirements..."
    },
    "user": {
      "scenario": {
        "reason_for_call": "Robert Williams has an X7 on order...",
        "known_info": "name: Robert Williams; date_of_birth: ...",
        "unknown_info": "Does not know the specific document requirements...",
        "task_instructions": "You are Robert Williams, a returning BMW customer..."
      }
    },
    "ground_truth": { ... },
    "rewards": [ ... ]
  }
}
```

- `responses_create_params.input` is `[]` — prompts come from the environment's `seed_session`
- `task_data.user.scenario` drives the user model's behavior (what the simulated customer knows, how they should act)
- `task_data.ground_truth` contains expected answers for reward computation
- `task_data.rewards` defines the reward functions to apply

Available task data files cover multiple domains and difficulty levels:

| Domain | Files |
|--------|-------|
| Car sales | `car_sales_easy.jsonl`, `car_sales_medium.jsonl`, `car_sales_hard.jsonl` |
| Health care | `health_care_easy.jsonl`, `health_care_medium.jsonl`, `health_care_hard.jsonl` |
| Hotel concierge | `hotel_concierge_easy.jsonl`, `hotel_concierge_hard.jsonl`, `hotel_concierge_medium.jsonl` |
| Credit card | `credit_card_hard.jsonl` |
| Example (mixed) | `example.jsonl` |

## Config Walkthrough

The config at `patronus/scripts/envs/dialog/configs/grpo_dialog.yaml` has these key settings:

| Setting | Value | Why |
|---------|-------|-----|
| `grpo.num_prompts_per_step` | 4 | Conservative for single-GPU; increase for production |
| `grpo.num_generations_per_prompt` | 4 | Each runs a full multi-turn dialog episode (16 total per step) |
| `grpo.max_rollout_turns` | 1 | NeMo-Gym handles multi-turn internally (max_turns=50 in agent config) |
| `grpo.skip_reference_policy_logprobs_calculation` | true | No KL penalty (reference_policy_kl_penalty: 0) |
| `loss_fn.reference_policy_kl_penalty` | 0 | No KL penalty — dialog tasks benefit from more exploration |
| `policy.max_total_sequence_length` | 4096 | Dialog episodes can produce long trajectories |
| `policy.generation.vllm_cfg.expose_http_server` | true | Required for NeMo-Gym to call vLLM |
| `policy.generation.vllm_cfg.http_server_serving_chat_kwargs.enable_auto_tools` | true | Enables tool calling for dialog environments |
| `env.should_use_nemo_gym` | true | Enables NeMo-Gym rollout path |
| `env.nemo_gym.config_paths` | vLLM + patronus_dialog configs | Points to model and dialog server YAMLs |
| `data.default.dataset_name` | `NemoGymDataset` | Loads raw task lines as `extra_env_info` |
| `data.default.processor` | `nemo_gym_data_processor` | Parses JSON string at batch time |
| `grpo.max_val_samples` | null | Inferred from validation dataset size (Gym principle: no hidden preprocessing) |

### LoRA Variants

Two LoRA config variants are provided:

- **`grpo_dialog_lora_1gpu.yaml`** — LoRA enabled, `cpu_offload: false` (compatible with single GPU)
- **`grpo_dialog_lora_multigpu.yaml`** — LoRA enabled, `cpu_offload: true` (requires 2+ GPUs)

The split is necessary because CPUOffload is incompatible with single-GPU AutoModel setups.

## Running

### Option 1: Direct GRPO training

```bash
cd /path/to/nvidia-nemo-rl

uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml
```

### Option 2: Via run-training.sh wrapper

```bash
patronus/scripts/run-training.sh \
    --algorithm grpo_dialog \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    --checkpoint-dir /tmp/checkpoints \
    --log-dir /tmp/logs
```

The wrapper automatically copies NeMo-Gym dependencies and installs the integrations package.

### Option 3: Trajectory collection only (no training)

Set `env.nemo_gym.is_trajectory_collection: true` in the config (or via CLI override) to collect rollouts without training. Results are logged to `trajectory_collection.jsonl` in the log directory. Useful for evaluation and data analysis.

```bash
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    env.nemo_gym.is_trajectory_collection=true
```

## Reward Flow

The reward the model trains on follows this path:

```
gym-dialog-core reward functions
  → Resource server /verify endpoint
    → PatronusDialogVerifyResponse(reward=0.72, reward_details={...})
      → NeMo-Gym full_result["reward"] = 0.72
        → total_reward tensor for GRPO loss
```

1. The resource server's `/verify` endpoint runs gym-dialog-core reward functions against the dialog transcript and ground truth
2. The dialog agent packs the result into `PatronusDialogVerifyResponse.reward` (float) with additional details (`reward_avg`, `reward_explanation`, `reward_details`, `dialog_transcript`)
3. NeMo RL accesses `full_result["reward"]` for training
4. GRPO uses this scalar to compute group-relative advantages across the 4 generations per prompt

The `reward_details`, `reward_explanation`, and `dialog_transcript` fields are **logged but not used for training**. Only the scalar `reward` drives policy updates.

## Scaling

For multi-GPU / multi-node training, adjust:

- `cluster.gpus_per_node` and `cluster.num_nodes`
- `grpo.num_prompts_per_step` (scale with GPU count)
- `policy.generation.vllm_cfg.tensor_parallel_size` (for larger models)
- `policy.max_total_sequence_length` (increase for complex dialog scenarios)
- `policy.generation.colocated.enabled: false` with dedicated generation resources for large-scale runs
- Use domain-specific task data files (e.g., `car_sales_hard.jsonl`) for targeted training

## User Model Configuration

The user model is configured in the NeMo-Gym config (`patronus_dialog.yaml`):

```yaml
user_model:
  responses_api_models:
    openai_model:
      entrypoint: app.py
      openai_base_url: ${user_base_url}
      openai_api_key: ${user_api_key}
      openai_model: ${user_model_name}
```

The user model can be any OpenAI-compatible endpoint. For local development, it can point to the same vLLM instance as the policy model (different model) or an external API like OpenAI.

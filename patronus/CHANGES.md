# Patronus NeMo-RL — Changes

This document consolidates all code changes, workarounds, and bug fixes for Patronus work on NeMo-RL.

---

## Table of Contents

- [Repo Sync](#repo-sync)
- [Environment & Dependency Changes](#environment--dependency-changes)
- [CUDA 12.8 Workarounds](#cuda-128-workarounds)
- [Config Changes](#config-changes)
- [Code Changes (Dialog Training)](#code-changes-dialog-training)
- [Bug Fixes (Codebase Exploration / General)](#bug-fixes-codebase-exploration--general)
- [Data Changes](#data-changes)
- [Model-Specific Notes](#model-specific-notes)
- [Checkpoint Conversion & Upload](#checkpoint-conversion--upload)
- [Troubleshooting](#troubleshooting)
- [Known Issues & Bugs](#known-issues--bugs)
- [Open Issues for NVIDIA](#open-issues-for-nvidia)
- [File Reference](#file-reference)

---

## Repo Sync

This is a private downstream of [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL). We track upstream via a second remote and merge periodically.

```bash
# One-time setup
git remote add upstream https://github.com/NVIDIA-NeMo/RL.git
git remote set-url --push upstream no_push

# Update from upstream
git checkout main && git fetch upstream && git merge --no-ff upstream/main
git submodule update --init --recursive && git push origin main
```

Rules: Always push to `origin`, never to `upstream`. Use `--no-ff` merges. Always update submodules after merging.

---

## Environment & Dependency Changes

| Change | Why |
|--------|-----|
| `git submodule update --init --recursive` | All submodules (Gym, Automodel, Megatron-LM, Megatron-Bridge) were empty |
| `uv sync --extra vllm` | Install vLLM in the main venv |
| `uv pip install -e 3rdparty/Automodel-workspace/Automodel` | `nemo_automodel` needed by DTensor policy workers |
| `uv pip install -e 3rdparty/Gym-workspace/Gym` | `nemo_gym` needed by NemoGym Ray actor |
| `uv pip install patronus/scripts/dependencies/patronus-nemo-gym-integrations` | Dialog environment integration |
| `uv pip install mamba-ssm causal-conv1d` (with LD_LIBRARY_PATH) | Required for Nemotron Nano (NemotronH/Mamba architecture) |

---

## CUDA 12.8 Workarounds

NeMo-RL pins PyTorch to `cu129` wheels (CUDA 12.9). When the host has CUDA 12.8, several things break.

### 1. LD_LIBRARY_PATH for nvJitLink

```bash
export LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH}
```

Forces PyTorch to use its bundled 12.9 `libnvJitLink.so.12` instead of system 12.8, fixing `undefined symbol: __nvJitLinkGetErrorLogSize_12_9`.

### 2. Disable deep_ep in pyproject.toml

Commented out `deep_ep` — it compiles CUDA kernels at install time using system `nvcc` (12.8) against PyTorch's cu129 headers. Only needed for DeepSeek-style MoE, not dense models.

### 3. NEMO_RL_PY_EXECUTABLES_SYSTEM=1

Skips per-worker Ray venv builds that trigger CUDA compilation. Patched `ray_actor_environment_registry.py` to also cover DTensor, Automodel, and NemoGym workers (originally only vLLM/SGLang/MCore).

### 4. Meta tensor patch in nemo_automodel

Guard `.item()` on meta tensors in `model_utils.py` — FSDP init on meta device produces meta gradient norms. Set to 0.0 instead of crashing.

### Proper fix

Use the project Docker image (`nvcr.io/nvidia/nemo-rl:v0.5.0`) or install CUDA 12.9 on the host.

---

## Config Changes

### grpo_dialog.yaml (main training config)

| Change | Why |
|--------|-----|
| `save_optimizer: true` added to checkpointing | Missing required key caused `KeyError` |
| `max_total_sequence_length: 16384` → `24576` | Dialog prompts exceed 16K with reasoning tokens |
| `activation_checkpointing: true` | Reduce training memory |
| `colocated.enabled: false`, `gpus_per_node: 2` | Separate vLLM from training GPUs to avoid OOM |
| `gpu_memory_utilization: 0.9` | Dedicated vLLM GPUs can use more memory |
| `wandb_enabled: true` | Monitoring |
| Validation set: `car_sales_hard.jsonl` | Better eval signal |

### NeMo-Gym dialog config (patronus_dialog.yaml)

| Change | Why |
|--------|-----|
| Hardcoded `max_turns: 25` → `12` (was `${max_turns}`) | OmegaConf interpolation didn't resolve; shorter to avoid context overflow |
| Hardcoded OpenAI credentials (was `${user_base_url}` etc.) | Same interpolation issue |

### Evolution across versions

| Parameter | V1 | V2 | V3 (current) |
|-----------|----|----|---------------|
| Tool parser | None | `qwen3_coder` | `qwen3_coder` |
| Reasoning parser | None | `nano_v3` | `nano_v3` |
| Reward | Binary AND | Mean of 3 checks | Mean of 3 checks |
| GRPO mode | Sync | Async (age=2) | Async (age=2) |
| Group size | 4 | 8 | 8 |
| LR | 5e-6 | 2.81e-6 | 2.81e-6 |
| Max turns | 25 | 12 | 12 |
| Training | Full FT | Full FT | LoRA rank 16 |
| Max seq len | 16384 | 16384 | 24576 |

---

## Code Changes (Dialog Training)

| File | Change | Why |
|------|--------|-----|
| `nemo_rl/distributed/model_utils.py` | Chunked `log_softmax` (512 positions at a time) | Full `(1, 8192, 151936)` log_softmax allocated ~4.6GB, causing OOM |
| `nemo_rl/environments/nemo_gym.py:196` | Non-contiguous token assertion → warn+skip with `loss_multiplier=0` | vLLM truncates long dialogs; reasoning parser strips tokens |
| `nemo_rl/experience/rollouts.py` | `loss_multiplier=0` for skipped samples | Prevents crashed samples from contributing to gradient |
| `nemo_rl/models/generation/vllm/vllm_worker_async.py` | Non-monotonic trajectory assertion → warn+skip; reasoning parser plugin loading | Tool parser restructures tokens, breaking monotonicity |
| `nemo_rl/distributed/ray_actor_environment_registry.py` | DTensor, Automodel, NemoGym workers respect `USE_SYSTEM_EXECUTABLE` | Originally only covered vLLM/SGLang/MCore |
| `3rdparty/.../patronus_dialog/app.py` | Mean reward: `sum(scores)/len(scores)` instead of AND gate | Binary AND gave zero gradient across all samples |
| `3rdparty/.../Automodel/.../model_utils.py` | Guard `.item()` on meta tensors | torch 2.10 + torchao version mismatch |

---

## Bug Fixes (Codebase Exploration / General)

### CPUOffload crash on single-GPU with AutoModel/FSDP2

`nemo_rl/models/automodel/setup.py` blocks `CPUOffloadPolicy` when `world_size == 1` — FSDP2 offloading requires multi-GPU sharding. Also, `sequence_parallel: true` with `tensor_parallel_size: 1` is a no-op.

**Fix**: Split LoRA config into two variants:
- `grpo_codebase_exploration_lora_1gpu.yaml` — `cpu_offload: false`, `sequence_parallel: false`
- `grpo_codebase_exploration_lora_multigpu.yaml` — `cpu_offload: true`, `sequence_parallel: true`, `gpus_per_node: 2+`

**Files**: `patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration_lora_1gpu.yaml`, `grpo_codebase_exploration_lora_multigpu.yaml`

### Docker CLI missing from training container

`DockerRuntime.build_launch()` in `runtimes.py` runs `["docker", "run", ...]` as a subprocess, but `docker` CLI was not installed in the training container. Also, runtime was hardcoded as `"docker"`.

**Fix**: Added `docker.io` to `patronus/Dockerfile` apt-get. Added configurable `container_runtime` field to `PatronusMCPAgentConfig` (default: `"docker"`).

**Files**: `patronus/Dockerfile`, `patronus/scripts/envs/codebase_exploration/dependencies/responses_api_agents/patronus_mcp_agent/app.py`, `patronus_mcp_agent.yaml`

**Status**: BLOCKED on EKS — EKS uses containerd (no Docker daemon/socket). Codebase exploration gym works locally only.

### Missing patronus-nemo-gym-integrations in Gym workspace

The agent's `requirements.txt` references `patronus-nemo-gym-integrations` via relative path, but the source directory wasn't copied into the Gym workspace. NeMo-Gym agent process creates its own venv separate from the driver's venv.

**Fix**: Added fourth `cp -r` in `run-training.sh`: `cp -r "$DEPS/patronus-nemo-gym-integrations" "$NEMO_GYM/"`

**Files**: `patronus/scripts/run-training.sh`

### Missing agent_ref in task JSONL data

NeMo-Gym's low-level `run_examples()` API (used by NeMo RL) accesses `row["agent_ref"]["name"]` directly with no fallback. Task JSONL files were missing this field.

**Fix**: Added `agent_ref` to every line in task JSONL files:
```json
{"agent_ref": {"type": "responses_api_agents", "name": "patronus_mcp_simple_agent"}, ...}
```

**Files**: `patronus/scripts/envs/codebase_exploration/dependencies/resources_servers/patronus_mcp_agent/data/*.jsonl`

### PatronusMCPAgent missing aggregate_metrics method

`setup_webserver()` registers `/aggregate_metrics` endpoint pointing to `self.aggregate_metrics`, but the method doesn't exist. Only needed by dataset viewer, not GRPO training.

**Fix**: Removed `/aggregate_metrics` endpoint registration. Same bug exists in upstream `patronus-nemo-gym-integrations`.

**Files**: `patronus/scripts/envs/codebase_exploration/dependencies/responses_api_agents/patronus_mcp_agent/app.py`

### policy_base_url list type error

`nemo_rl/environments/nemo_gym.py` sets `policy_base_url` as a list of vLLM endpoint URLs. `AsyncOpenAI(base_url=...)` expects a string, not a list.

**Fix**: Round-robin across the URL list using `itertools.cycle`. Single GPU cycles over one URL; multi-GPU distributes load across all vLLM instances.

**Files**: `patronus/scripts/envs/codebase_exploration/dependencies/responses_api_agents/patronus_mcp_agent/app.py`

### concatenate_datasets incompatible with PreservingDataset

`concatenate_datasets()` only accepts HF `Dataset` objects. With `use_preserving_dataset: true`, datasets are `PreservingDataset` (not HF Dataset subclass), causing `ValueError`.

**Fix**: Check for `PreservingDataset` instances and flatten `.data` lists instead:
```python
if any(isinstance(d, PreservingDataset) for d in train_datasets):
    merged_data = PreservingDataset([item for d in train_datasets for item in d])
else:
    merged_data = concatenate_datasets(train_datasets)
```

**Files**: `patronus/scripts/algorithms/run_sft.py` (upstream `examples/run_sft.py` still has this bug)

### Sampling parameter propagation in dialog agent

The dialog agent's `Agent` class rebuilt fresh request bodies for each dialog turn, dropping sampling params (`temperature`, `top_p`). The colocated vLLM server asserts these match the GRPO config, causing `AssertionError` on every rollout.

**Fix**: Thread a `sampling_params` dict through the dialog agent. Extract non-structural fields from incoming `responses_create_params`, pass to assistant agent, include in final output.

**Files**: `patronus/scripts/dependencies/responses_api_agents/patronus_dialog_agent/app.py`, `agents.py`

### Reasoning parser incompatibility with GRPO multi-turn dialog

Reasoning parser strips `<think>` tokens from response text but they remain in `generation_token_ids`. Next turn's `prompt_token_ids` (computed from stripped history) doesn't match, failing the contiguous token assertion in `nemo_gym.py:195-201`.

**Fix**: Disabled reasoning parser for all dialog GRPO configs. Tool calling via `tool_parser: hermes` is unaffected.

**Files**: `examples/s3/configs/nvidia-nemo-rl/grpo_dialog*.yaml`

### Non-colocated vLLM for multi-GPU LoRA training

In colocated mode, vLLM and training share GPUs via sleep/wake. Memory handoff causes OOM on sequences >4k tokens.

**Fix**: Switched to non-colocated mode — vLLM on dedicated GPU, training on remaining GPUs. Layout on 4x L40S: 3 GPUs training (FSDP2 + LoRA + cpu_offload) + 1 GPU vLLM (0.9 util).

**Files**: `examples/s3/configs/nvidia-nemo-rl/grpo_dialog_lora_multigpu.yaml`

### Qwen3-4B model update for dialog configs

Updated dialog GRPO configs from `Qwen/Qwen2.5-1.5B-Instruct` to `Qwen/Qwen3-4B-Instruct-2507`.

**Files**: `examples/s3/configs/nvidia-nemo-rl/grpo_dialog*.yaml`

---

## Data Changes

| Change | Why |
|--------|-----|
| Added `agent_ref` to all JSONL files | NeMo-Gym `_post_subroutine` requires it to route tasks to the agent server |
| Created `car_sales_train.jsonl` (118 tasks = easy + medium) | Train set for V1 |
| Created `car_sales_train_v2.jsonl` (70 tasks = easy + 45% medium) | Smaller train set for V2+ |
| Created `car_sales_test_v2.jsonl` (124 tasks = 55% medium + hard) | Val set for V2+ |
| Created `car_sales_val_small.jsonl` (24 tasks) | Small val set for V3 (faster validation) |

---

## Model-Specific Notes

**Qwen3-4B**: Works with full FT or LoRA. 4 training GPUs sufficient. `_v2: true` works out of the box.

**Nemotron Nano 4B/30B**: Requires `force_hf: true` (Automodel's custom NemotronH uses `model.model.layers`, parallelizer expects `model.backbone.layers`). Requires `mamba-ssm` and `causal-conv1d`. LoRA with `use_triton: true` fails on CUDA 12.8; use `use_triton: false`.

---

## Checkpoint Conversion & Upload

```bash
# Convert to HuggingFace format
uv run python examples/converters/convert_dcp_to_hf.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    --dcp-ckpt-path results/grpo-dialog/step_N/policy/weights \
    --hf-ckpt-path results/grpo-dialog/step_N_hf

# Upload to HuggingFace
bash scripts/upload-checkpoint-to-hf.sh \
    --checkpoint results/grpo-dialog/step_N \
    --repo PatronusAI/your-model-name
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `undefined symbol: __nvJitLinkGetErrorLogSize_12_9` | Set `LD_LIBRARY_PATH` (CUDA 12.8/12.9 mismatch) |
| `deep_ep` compilation failure | Comment out in `pyproject.toml` |
| `Tensor.item() cannot be called on meta tensors` | Apply Automodel meta tensor patch |
| `No module named 'nemo_gym'` / `'nemo_automodel'` | Install from 3rdparty/ editable |
| `Interpolation key not found` | Hardcode values in `patronus_dialog.yaml` |
| `KeyError: 'agent_ref'` | Run agent_ref injection script on JSONL data |
| `CUDA out of memory` during log_softmax | Already patched with chunked log_softmax |
| `Non-contiguous messages` assertion | Disable reasoning parser, or use patched nemo_gym.py |
| `'NemotronHForCausalLM' has no attribute 'backbone'` | Set `automodel_kwargs.force_hf: true` |
| Ray socket errors | `pkill -9 -f raylet; rm -rf /tmp/ray/` |
| vLLM token length > max_model_len | Increase `max_total_sequence_length` |
| `save_optimizer` KeyError | Add `save_optimizer: true` to checkpointing config |
| LoRA Triton compilation error | Set `lora_cfg.use_triton: false` |

---

## Known Issues & Bugs

### Non-contiguous token assertion (nemo_gym.py:196)

When vLLM truncates long dialogs to fit `max_model_len`, accumulated `seen_token_ids` no longer match the truncated prompt prefix. Also triggered by reasoning parser stripping `<think>` tokens. Patched to warn+skip with `loss_multiplier=0` instead of crashing.

### 16K token overflow stall

Dialogs with tool calls + reasoning tokens grow to exactly 16,385 tokens (1 over limit). Async GRPO generation retries forever. Fix: increase `max_total_sequence_length` to 24K+ or reduce `max_turns`.

### vLLM weight refit crash

Engine dies after ~10-15 full weight refits in async GRPO. Full 4B state dict transferred even though LoRA only modifies 33M params. Workaround: crash-restart with `save_period: 5`.

### Nemotron-specific issues

- `force_hf: true` required (Automodel vs HF model structure mismatch)
- No SDPA support (blocks context parallelism)
- LoRA Triton kernels fail on CUDA 12.8 (use `use_triton: false`)
- Reasoning tokens inflate context ~4x vs non-reasoning models

---

## Open Issues

1. vLLM weight refit memory leak/fragmentation causing engine death after ~10-15 cycles
2. LoRA-only partial weight refit breaks tool calling (vLLM `load_weights` expects full state dict)
3. FP8 KV cache assertion blocks BF16 model usage (vLLM itself supports it)
4. Non-contiguous token assertion with reasoning parser (we patched to warn+skip)
5. Non-monotonic trajectory assertion with tool parser (we patched to warn+skip)

---

## File Reference

| File | Purpose |
|------|---------|
| `patronus/scripts/envs/dialog/configs/grpo_dialog.yaml` | Main training config |
| `patronus/scripts/envs/dialog/run_grpo_dialog.py` | Training entry point |
| `3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/configs/patronus_dialog.yaml` | NeMo-Gym dialog env config |
| `3rdparty/Gym-workspace/Gym/env.yaml` | API keys for NeMo-Gym |
| `nemo_rl/distributed/ray_actor_environment_registry.py` | Ray worker Python env mapping |
| `nemo_rl/distributed/model_utils.py` | Chunked log_softmax patch |
| `scripts/setup-bare-metal.sh` | Automated setup script |
| `scripts/run-bare-metal.sh` | Training launcher |
| `scripts/upload-checkpoint-to-hf.sh` | Checkpoint upload to HuggingFace |


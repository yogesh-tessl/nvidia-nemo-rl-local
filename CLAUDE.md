# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NeMo RL is NVIDIA's open-source post-training library for multimodal models (LLMs, VLMs). It supports algorithms like GRPO, DAPO, SFT, DPO, Reward Modeling, and On-policy Distillation, scaling from 1 GPU to thousands. Built on **Ray** for distributed orchestration with **uv** as the package manager.

## Common Commands

```bash
# Install dependencies (inside Docker container or with CUDA available)
uv sync --frozen --all-extras --all-groups
# If --frozen fails (lockfile out of date), drop the flag:
# uv sync --all-extras --all-groups

# Run all unit tests (requires 2+ GPUs)
uv run pytest tests/unit/ --durations=15 -s -rA -x

# Run a single test file
uv run pytest tests/unit/path/to/test_file.py -x

# Run a single test
uv run pytest tests/unit/path/to/test_file.py::TestClass::test_name -x

# Lint and format
uv run ruff check . --fix
uv run ruff format .

# Type check
uv run --group dev pyrefly check

# Run pre-commit hooks
uv run --group dev pre-commit run --all-files

# Run a training script
uv run python examples/run_grpo.py --config examples/configs/recipes/llm/some-recipe.yaml

# Minimize-check recipe configs (required before committing recipes)
./tools/config_cli.py minimize-check examples/configs/recipes/llm/some-recipe.yaml
```

**Important**: Always use `uv run` instead of activating a venv and calling `python` directly.

## Architecture

### Training Backends (nemo_rl/models/)
- **DTensor** (`dtensor/`): PyTorch-native FSDP2/TP/SP/CP parallelization. Default backend, simpler setup.
- **Megatron Core** (`megatron/`): NVIDIA's high-performance training with 6D parallelism, FP8, MoE, pipeline parallelism.
- **Automodel** (`automodel/`): NeMo Automodel integration, used by DTensor V2 for model setup and LoRA.

### Generation Backends (nemo_rl/models/generation/)
- **vLLM** (`vllm/`): Primary inference backend. Supports colocated (shared GPUs) and dedicated (separate GPUs) deployment.
- **SGLang** (`sglang/`): Experimental alternative (conflicts with fsdp/automodel/mcore/vllm extras).

### Core Components
- **`nemo_rl/algorithms/`**: Training algorithms (GRPO, SFT, DPO, RM, distillation). `grpo.py` is the central RL algorithm.
- **`nemo_rl/models/policy/lm_policy.py`**: Main `Policy` class that bridges training and generation backends. Creates `RayWorkerGroup` of backend-specific workers, handles data sharding via `NamedSharding`, dispatches work, and aggregates results.
- **`nemo_rl/distributed/`**: Ray-based distributed infrastructure. `batched_data_dict.py` is the core data container; `worker_groups.py` manages Ray worker groups; `virtual_cluster.py` handles GPU allocation via placement groups; `named_sharding.py` maps ranks to parallelism axes.
- **`nemo_rl/experience/rollouts.py`**: Rollout generation and experience management.
- **`nemo_rl/environments/`**: RL reward environments (math, code, VLM, reward model, NeMo Gym).
- **`nemo_rl/data/`**: Data loading, chat templates, sequence packing, multimodal utilities.
- **`nemo_rl/utils/logger.py`**: Logging (WandB, TensorBoard, MLflow, SwanLab).

### Entry Points
All in `examples/`: `run_grpo.py`, `run_sft.py`, `run_dpo.py`, `run_rm.py`, `run_distillation.py`, `run_eval.py`, `run_vlm_grpo.py`, `run_vlm_sft.py`. Each takes a `--config` YAML path plus optional Hydra-style CLI overrides.

### 3rd Party Submodules
Git submodules under `3rdparty/` (Megatron-LM, Megatron-Bridge, Automodel, Gym) are integrated as uv workspace members. If you see `ModuleNotFoundError: No module named 'megatron'`, run `git submodule update --init --recursive`.

### Multi-Worker Virtual Environments
The driver script runs with default dependencies, but spawns worker types in isolated Python environments to avoid dependency conflicts:

| Worker Type | PY_EXECUTABLE | Extra |
|-------------|--------------|-------|
| Policy (DTensor) | `FSDP` | `fsdp` |
| Policy (DTensor V2) | `AUTOMODEL` | `automodel` |
| Policy (Megatron) | `MCORE` | `mcore` |
| Generation (vLLM) | `VLLM` | `vllm` |
| Generation (SGLang) | `SGLANG` | `sglang` |

Mapping is in `nemo_rl/distributed/ray_actor_environment_registry.py`. The `sglang` extra conflicts with `vllm`, `fsdp`, `automodel`, and `mcore` (enforced in `pyproject.toml`).

Set `NRL_FORCE_REBUILD_VENVS=true` to force-rebuild worker virtual environments after dependency changes.

## Key Architectural Patterns

### Colocated vs Dedicated Generation
- **Colocated** (default): Training and vLLM share the same GPUs. Training "sleeps" (offloads) while vLLM generates, then "wakes" to train. Uses IPC/ZMQ for weight transfer.
- **Dedicated**: Separate GPU pools for training and generation. Can overlap. Uses NCCL broadcast via `StatelessProcessGroup` for weight transfer.

### Weight Refitting
After each training step, updated weights must reach the generation engine. Two mechanisms:
- **IPC/ZMQ** (colocated): Training workers create CUDA IPC handles, send via ZMQ sockets (`ipc:///tmp/{GPU_UUID}.sock`). Zero-copy on same GPU.
- **NCCL broadcast** (dedicated): `StatelessProcessGroup` creates a standalone NCCL communicator bridging training and vLLM workers (which have independent `torch.distributed` worlds).

For Megatron, weights are converted from Megatron internal format back to HuggingFace format during refitting (vLLM expects HF format).

### LoRA (DTensor V2)
- Requires `_v2: true` in `dtensor_cfg` (default).
- `use_triton: true` enables Triton LoRA kernels but is **incompatible with TP > 1** and can cause **bf16/fp32 dtype mismatch errors**. Use `use_triton: false` to fall back to PyTorch LoRA if you hit Triton compilation errors.
- LoRA checkpoint saving merges adapters back into base weights via `dtensor_params_generator()`.

## Configuration System

### YAML Inheritance
Configs use `defaults:` key to inherit from parent configs (relative paths resolved from config's directory). Child values deep-merge over parent. Use `_override_: true` to completely replace a section.

### CLI Overrides
After YAML loading, Hydra-style overrides are applied. Only existing keys can be modified (struct mode):
```bash
uv run python examples/run_sft.py --config examples/configs/sft.yaml sft.max_num_epochs=5 policy.optimizer.kwargs.lr=1e-5
```

### Config Minimize-Check
Recipe configs under `examples/configs/recipes/` must be minimized. The pre-commit hook runs `./tools/config_cli.py minimize-check` to prevent configs from silently inheriting wrong defaults after upstream changes.

### Key Convention
**YAML is the single source of truth for config defaults.** Never set non-`None` defaults in Python code. Use `policy_cfg["precision"]` not `policy_cfg.get("precision", "bfloat16")`. Config TypedDicts use `typing.NotRequired` for optional fields.

## Code Style
- Python 3.12+, Google Python Style Guide, Google-style docstrings
- Ruff for linting and formatting (v0.9.9, line-length 120, rules: D + F, convention: google). Tests and `__init__.py` have relaxed rules.
- Pyrefly for type checking (incremental adoption via whitelist)
- Taplo for TOML formatting
- Markdown filenames must use hyphens, not underscores

## Testing
- Unit tests in `tests/unit/` mirror `nemo_rl/` structure
- Functional tests in `tests/functional/` are shell scripts running end-to-end
- Nightly/release test suites in `tests/test_suites/`
- Pytest markers: `run_first`, `mcore`, `hf_gated`, `automodel`, `vllm`, `sglang`
- Add `# pragma: no cover` on all `@ray.remote` classes/functions (Ray actors run in separate processes, coverage doesn't apply)

## New Model Support Checklist
1. Recipe YAML under `examples/configs/recipes/{llm,vlm}/`
2. Driver script under `tests/test_suites/{llm,vlm}/`
3. Add to `tests/test_suites/nightly.txt`
4. Recipe naming: `<algo>-<model>-<nodes>n<gpus>g-<strategy>[-modifiers].yaml`

## Commits and CI
- Conventional commit format required (e.g., `feat:`, `fix:`, `chore:`, `refactor:`)
- All commits must be signed off: `git commit --signoff -m "feat: description"` (DCO requirement)
- Non-test Python and shell files need the NVIDIA Apache 2.0 copyright header:
  ```python
  # Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
  #
  # Licensed under the Apache License, Version 2.0 (the "License");
  # you may not use this file except in compliance with the License.
  # You may obtain a copy of the License at
  #
  #     http://www.apache.org/licenses/LICENSE-2.0
  #
  # Unless required by applicable law or agreed to in writing, software
  # distributed under the License is distributed on an "AS IS" BASIS,
  # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  # See the License for the specific language governing permissions and
  # limitations under the License.
  ```
- CI levels controlled via PR labels: `CI:L0` (unit+lint), `CI:L1` (+functional GPU), `CI:L2` (+convergence), `CI:docs`

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `NRL_FORCE_REBUILD_VENVS=true` | Force rebuild of worker virtual environments |
| `NRL_IGNORE_VERSION_MISMATCH=1` | Bypass container/code version check (not recommended) |
| `NRL_VIRTUAL_CLUSTER_MAX_RETRIES` | Ray cluster init retries (default: 6) |
| `NRL_MEGATRON_CHECKPOINT_DIR` | Custom Megatron checkpoint directory |
| `NRL_REFIT_BUFFER_MEMORY_RATIO` | Weight refitting memory ratio (default: 0.3 for GRPO, 0.02 for packed) |
| `NRL_REFIT_NUM_BUFFERS` | Number of weight refitting buffers (default: 2) |
| `NRL_NSYS_WORKER_PATTERNS` | Nsight profiling worker patterns (must pair with `NRL_NSYS_PROFILE_STEP_RANGE`) |
| `NRL_SKIP_DISTILLATION_TOKENIZER_CHECK=true` | Skip distillation tokenizer consistency check |
| `NEMO_RL_PY_EXECUTABLES_SYSTEM=1` | Use system Python instead of uv-managed environments |
| `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64` | Helps with OOM on models without FlashAttention2 support |

## Troubleshooting

| Issue | Solution |
|-------|---------|
| `ModuleNotFoundError: megatron` | `git submodule update --init --recursive` then `NRL_FORCE_REBUILD_VENVS=true uv run ...` |
| CUDA OOM after a few iterations | Set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64` in env vars or `policy.dtensor_cfg.env_vars` |
| Triton LoRA compilation error (bf16/fp32 mismatch) | Set `use_triton: false` in `lora_cfg` |
| Config silently uses wrong defaults | Run `./tools/config_cli.py minimize-check <config.yaml>` |
| `token_mult_prob_error > 1.05` | Align `train_micro_batch_size == logprob_batch_size`, or reduce TP, or enable `force_on_policy_ratio` |

## Key Documentation
- Design docs: `docs/design-docs/` (training backends, generation, dependency management, env vars, loss functions)
- User guides: `docs/guides/` (GRPO, SFT, DPO, RM, async GRPO, DTensor TP accuracy, DAPO, DeepSeek)
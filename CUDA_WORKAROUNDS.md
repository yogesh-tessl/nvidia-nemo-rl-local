# CUDA 12.8 vs 12.9 Workarounds

This documents the workarounds applied to run NeMo-RL on a machine with CUDA 12.8 toolkit, while the project targets CUDA 12.9 (via PyTorch cu129 wheels).

## Problem

NeMo-RL pins PyTorch to `cu129` wheels (CUDA 12.9). When the host machine has CUDA 12.8 toolkit installed, several things break:

1. **Runtime symbol mismatch** — PyTorch loads the system's `libnvJitLink.so.12` (12.8) instead of its bundled 12.9 version, causing `undefined symbol: __nvJitLinkGetErrorLogSize_12_9`.
2. **Build failures** — Packages like `deep_ep` compile CUDA C++ extensions using the system's `nvcc` (12.8) against PyTorch's 12.9 headers, causing compilation errors.
3. **Ray worker venv builds** — Ray creates separate venvs per worker type, each triggering fresh `uv sync` that attempts to compile CUDA extensions.
4. **Version mismatches** — `torchao` requires torch >= 2.11.0 but we have 2.10.0+cu129, causing `nemo_automodel` to crash on meta tensors.

## Workarounds Applied

### 1. LD_LIBRARY_PATH for nvJitLink

Force PyTorch to use its own bundled CUDA libs instead of the system's:

```bash
export LD_LIBRARY_PATH=/path/to/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH}
```

**Why**: The pip-installed `nvidia-nvjitlink-cu12` package contains the correct 12.9 version of `libnvJitLink.so.12`. By prepending it to `LD_LIBRARY_PATH`, the dynamic linker finds it before the system's 12.8 version.

### 2. Disable deep_ep in pyproject.toml

```diff
-  "deep_ep @ git+https://github.com/deepseek-ai/DeepEP.git@...",
+  # "deep_ep @ git+https://github.com/deepseek-ai/DeepEP.git@...",  # disabled: CUDA 12.8/12.9 mismatch
```

**Why**: `deep_ep` compiles CUDA kernels at install time using `nvcc`. The system's nvcc (12.8) cannot compile against PyTorch's cu129 headers. `deep_ep` is only needed for DeepSeek-style expert parallelism (MoE models), not for standard dense models like Qwen3.

### 3. NEMO_RL_PY_EXECUTABLES_SYSTEM=1

```bash
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
```

**Why**: By default, Ray workers each get their own venv (built via `uv sync`), which triggers CUDA extension compilation. This env var forces all workers to use the system Python (the main uv venv), skipping per-worker venv builds entirely.

**Additional change**: The `NEMO_RL_PY_EXECUTABLES_SYSTEM` flag originally only covered vLLM, SGLang, and Megatron workers. We patched `ray_actor_environment_registry.py` to also cover DTensor, Automodel, and NemoGym workers:

```python
# Before:
"...DTensorPolicyWorker": PY_EXECUTABLES.FSDP,
"...DTensorPolicyWorkerV2": PY_EXECUTABLES.AUTOMODEL,
"...NemoGym": PY_EXECUTABLES.NEMO_GYM,

# After:
"...DTensorPolicyWorker": PY_EXECUTABLES.SYSTEM if USE_SYSTEM_EXECUTABLE else PY_EXECUTABLES.FSDP,
"...DTensorPolicyWorkerV2": PY_EXECUTABLES.SYSTEM if USE_SYSTEM_EXECUTABLE else PY_EXECUTABLES.AUTOMODEL,
"...NemoGym": PY_EXECUTABLES.SYSTEM if USE_SYSTEM_EXECUTABLE else PY_EXECUTABLES.NEMO_GYM,
```

### 4. Meta tensor patch in nemo_automodel

```diff
# 3rdparty/Automodel-workspace/Automodel/nemo_automodel/components/utils/model_utils.py
 if isinstance(local_sq_norm, torch.Tensor):
-    local_sq_norm = local_sq_norm.item()
+    if local_sq_norm.is_meta:
+        local_sq_norm = 0.0
+    else:
+        local_sq_norm = local_sq_norm.item()
```

**Why**: When FSDP initializes models on a meta device, `_get_model_param_stats` accumulates a meta tensor for the gradient norm. Calling `.item()` on a meta tensor raises `RuntimeError`. This is likely a torch version issue (torchao warns it needs >= 2.11.0).

### 5. Additional packages installed manually

Because `NEMO_RL_PY_EXECUTABLES_SYSTEM=1` skips per-worker venv creation, all dependencies must be in the main venv:

```bash
uv pip install -e 3rdparty/Automodel-workspace/Automodel              # nemo_automodel
uv pip install -e 3rdparty/Gym-workspace/Gym                           # nemo_gym
uv pip install patronus/scripts/dependencies/patronus-nemo-gym-integrations  # dialog env
```

## Proper Fix

Run in the project's Docker image, which has CUDA 12.9 + all extensions pre-compiled:

```bash
docker run --gpus all nvcr.io/nvidia/nemo-rl:v0.5.0 ...
```

Or install CUDA 12.9 toolkit on the host machine alongside the existing 12.8.

## Full Run Command

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
LD_LIBRARY_PATH=/workspace/yoshinari/nvidia-nemo-rl/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_all.jsonl \
    cluster.gpus_per_node=4
```

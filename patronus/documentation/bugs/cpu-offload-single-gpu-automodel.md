# CPUOffload Crash on Single-GPU with AutoModel/FSDP2

**Date**: 2026-03-25
**Affected config**: `grpo_codebase_exploration_lora_1gpu.yaml` (before fix)
**Instance type**: `g6e.4xlarge` (1 GPU)

## Error

```
NotImplementedError: CPUOffload doesn't work on single GPU for AutoModel.
If you need this feature, please file an issue on https://github.com/NVIDIA-NeMo/Automodel.
```

Full stack trace:

```
File "nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py", line 248, in __init__
    distributed_manager = setup_distributed(...)
File "nemo_rl/models/automodel/setup.py", line 298, in setup_distributed
    raise NotImplementedError(
        "CPUOffload doesn't work on single GPU for AutoModel."
    )
```

## Root cause

`nemo_rl/models/automodel/setup.py:296-301` explicitly blocks `CPUOffloadPolicy` when `world_size == 1`:

```python
if world_size == 1:
    if cpu_offload:
        raise NotImplementedError(
            "CPUOffload doesn't work on single GPU for AutoModel. "
            "If you need this feature, please file an issue on https://github.com/NVIDIA-NeMo/Automodel."
        )
    manager._setup_distributed()
```

FSDP2's `CPUOffloadPolicy` offloads parameter shards to CPU memory. With a single GPU, there is no sharding -- the full model lives on one device. CPU offloading in this case would just bounce tensors between CPU and GPU with no memory benefit, and the AutoModel FSDP2Manager doesn't support the single-GPU initialization path with offloading enabled.

## Additional warning

The log also showed:

```
[WARNING]: sequence_parallel=True, but tp_size=1 which has no effect.
Enable tp_size > 1 to use sequence parallelism.
```

`sequence_parallel: true` with `tensor_parallel_size: 1` is a no-op. It doesn't crash, but it's misleading in configs.

## Fix

Split the LoRA config into two variants:

| Config | `cpu_offload` | `sequence_parallel` | `cluster.gpus_per_node` | Use case |
|--------|--------------|--------------------|-----------------------|----------|
| `grpo_codebase_exploration_lora_1gpu.yaml` | `false` | `false` | 1 | Single-GPU (default) |
| `grpo_codebase_exploration_lora_multigpu.yaml` | `true` | `true` | 2+ | Multi-GPU |

Both configs keep `activation_checkpointing: true` (works on single GPU, saves memory).

## Resolution

**Files modified:**
- `patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration_lora_1gpu.yaml` — new config with `cpu_offload: false`, `sequence_parallel: false` for single-GPU
- `patronus/scripts/envs/codebase_exploration/configs/grpo_codebase_exploration_lora_multigpu.yaml` — new config preserving `cpu_offload: true`, `sequence_parallel: true` with `cluster.gpus_per_node: 2`
- `patronus/scripts/envs/codebase_exploration/README.md` — updated config reference table documenting all three variants

**Verified by:** re-running Kubeflow job on `g6e.4xlarge` (1 GPU) with the `_lora_1gpu.yaml` config — `DTensorPolicyWorkerV2.__init__()` no longer raises `NotImplementedError`.

## How to avoid this in the future

When writing configs with `cpu_offload: true`:
- Ensure `cluster.gpus_per_node >= 2` (or that Kubeflow overrides it to 2+)
- `cpu_offload` requires FSDP2 sharding across multiple GPUs
- `sequence_parallel` requires `tensor_parallel_size > 1` to have any effect

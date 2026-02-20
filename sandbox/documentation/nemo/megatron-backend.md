# Megatron Core Training Backend

> **When to use Megatron:** Pipeline parallelism (PP > 1), FP8 training, Mixture-of-Experts models, or large-scale training (>70B). For quick experiments or LoRA fine-tuning on models <7B, use the [DTensor backend](dtensor-backend.md) instead.

| Use Case | Recommended Backend |
|----------|-------------------|
| Quick experiments, small models (<7B) | DTensor |
| LoRA fine-tuning | DTensor V2 |
| Pipeline parallelism (PP > 1) | **Megatron** |
| FP8 training | **Megatron** |
| Mixture-of-Experts models | **Megatron** |
| Large-scale training (>70B) | **Megatron** |
| Existing Megatron checkpoints | **Megatron** |

**Related documents:**
- [Distributed Infrastructure](distributed-infrastructure.md) -- parallelism dimensions, weight refitting, colocation lifecycle
- [DTensor Backend](dtensor-backend.md) -- default training backend
- [Framework Overview](overview.md) -- architecture and terminology

---

## Architecture

The Megatron backend uses `MegatronPolicyWorker` as its Ray remote actor. Unlike DTensor (which uses HuggingFace models directly), Megatron converts HF weights to its internal format using **AutoBridge** (`megatron-bridge`).

```
Policy (lm_policy.py)
  └── RayWorkerGroup
        └── MegatronPolicyWorker (Ray remote actor, one per GPU)
              ├── megatron-bridge (HF ↔ Megatron weight conversion)
              ├── Megatron Core (parallelism, distributed optimizer, FP8)
              └── DistributedDataParallel or custom_FSDP
```

Selected when `megatron_cfg.enabled=true` in the policy config.

---

## How It Works

### Initialization

Each `MegatronPolicyWorker` on init: sets up Megatron distributed process groups → validates/converts HF weights to Megatron format via `megatron-bridge` → creates model with full parallelism → wraps in DDP or `custom_FSDP` → creates distributed optimizer → stores reference model copy (for GRPO KL).

### 6D Parallelism

| Dimension | Config Key | What It Splits |
|-----------|-----------|---------------|
| **TP** | `tensor_model_parallel_size` | Attention heads and MLP columns/rows |
| **PP** | `pipeline_model_parallel_size` | Model layers across stages (1F1B schedule) |
| **DP** | Inferred: `world_size / (TP * PP * CP * EP)` | Training data |
| **CP** | `context_parallel_size` | Sequence dimension for long contexts |
| **EP** | `expert_model_parallel_size` | MoE experts across ranks |
| **Expert TP** | `expert_tensor_parallel_size` | Individual expert weights |

> See [distributed-infrastructure.md](distributed-infrastructure.md#parallelism-dimensions) for detailed explanations, communication patterns, and composition examples.

### Training Step

When PP > 1, uses Megatron's **1F1B pipeline schedule** (micro-batches interleaved to keep all stages busy). Loss is broadcast from the last PP stage to all ranks. Gradient reduction handled by DDP/`custom_FSDP`.

### Logprob Computation

Data sharded across DP ranks → `megatron_forward_backward()` with `LogprobsPostProcessor` → for PP > 1, logits broadcast from last stage → returns `[batch_size, sequence_length]` logprobs.

---

## FP8 Training

FP8 reduces memory bandwidth and compute on Hopper+ GPUs (H100, H200). Uses E4M3 (forward) + E5M2 (backward) in "hybrid" mode.

```yaml
policy:
  megatron_cfg:
    fp8_cfg:
      enabled: true
      fp8_format: "hybrid"
      amax_history_len: 1024
      amax_compute_algo: "max"
```

Additional options: `blockwise_fp8`, `mxfp8`, `kv_cache_fp8`.

---

## Mixture-of-Experts (MoE)

```yaml
policy:
  megatron_cfg:
    moe_cfg:
      moe_grouped_gemm: true
      moe_token_dispatcher_type: "alltoall"
      moe_router_load_balancing_type: "aux_loss"
      moe_aux_loss_coeff: 0.001
    expert_model_parallel_size: 8
    expert_tensor_parallel_size: 1
```

EP distributes experts across ranks. Optional DeepEP for overlapped communication.

---

## LoRA/PEFT Support

```yaml
policy:
  megatron_cfg:
    peft:
      enabled: true
      target_modules: []     # Supports wildcards
      dim: 8
      alpha: 32
      lora_B_init_method: "zero"
      a2a_experimental: false
```

Megatron LoRA differences from DTensor: supports `lora_B_init_method`, `a2a_experimental`, wildcards in `target_modules`, works with all parallelism dimensions.

---

## Distributed Optimizer

Shards optimizer states across DP ranks, reducing per-GPU memory by `1/DP_size`. Supports partial CPU offload via `optimizer_offload_fraction`.

```yaml
policy:
  megatron_cfg:
    optimizer:
      use_distributed_optimizer: true
      optimizer_cpu_offload: false
```

---

## Weight Refitting

Megatron stores weights in its own format, so they must be **converted back to HuggingFace format** during refitting for vLLM. This conversion (via AutoBridge) adds overhead but is required because vLLM expects HF weight names and layouts.

> See [distributed-infrastructure.md](distributed-infrastructure.md#how-components-connect) for the full colocated and dedicated weight transfer workflows.

---

## Pipeline Parallelism Constraints

- Dynamic batching is NOT supported with PP > 1
- vLLM async engine is required for generation with PP > 1
- Unbalanced stages supported via `num_layers_in_first/last_pipeline_stage`

---

## Key Files

| File | Role |
|------|------|
| `nemo_rl/models/policy/workers/megatron_policy_worker.py` | Main worker -- init, train, logprobs, refit |
| `nemo_rl/models/megatron/setup.py` | Distributed setup, model import, parallelism config |
| `nemo_rl/models/megatron/train.py` | Forward-backward, loss/logprob post-processors |
| `nemo_rl/models/megatron/pipeline_parallel.py` | PP broadcast utilities |
| `3rdparty/megatron-bridge/` | HF ↔ Megatron weight conversion |

---

## Configuration Reference

```yaml
policy:
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 1
    pipeline_model_parallel_size: 1
    context_parallel_size: 1
    expert_model_parallel_size: 1
    activation_checkpointing: false
    apply_rope_fusion: true
    bias_activation_fusion: true
    moe_cfg:
      moe_grouped_gemm: false
      moe_token_dispatcher_type: "alltoall"
    fp8_cfg:
      enabled: false
      fp8_format: "hybrid"
    peft:
      enabled: false
      dim: 8
      alpha: 32
    optimizer:
      lr: 5e-6
      use_distributed_optimizer: true
    scheduler:
      warmup_steps: 50
      constant_steps: 1000000
    env_vars: {}
```

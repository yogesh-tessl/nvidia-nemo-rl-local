# DTensor/FSDP2 Training Backend

> **Recommendation:** Use **V2** (default, `_v2: true`). V1 is legacy and lacks LoRA support. DTensor is the default backend — use it for quick experiments, LoRA fine-tuning, and models where you don't need pipeline parallelism, FP8, or MoE. For those features, use the [Megatron backend](megatron-backend.md).

**Related documents:**
- [Distributed Infrastructure](distributed-infrastructure.md) -- parallelism dimensions, weight refitting, colocation lifecycle
- [Megatron Backend](megatron-backend.md) -- alternative backend for PP/FP8/MoE
- [Framework Overview](overview.md)

---

## Architecture

| Version | Worker Class | LoRA | Notes |
|---------|-------------|:---:|-------|
| V1 | `DTensorPolicyWorker` | No | Legacy, native PyTorch parallelization |
| V2 (default) | `DTensorPolicyWorkerV2` | Yes | Uses NeMo Automodel for model setup and LoRA |

The `Policy` class selects V2 when `dtensor_cfg._v2=true` (default).

---

## How It Works

### Model Loading and Parallelization

Each worker on init: sets up `torch.distributed` → creates `DeviceMesh` (DP, TP, CP axes) → loads model via HuggingFace `AutoModelForCausalLM` with `init_empty_weights()` → applies TP plan (`_parallelize_model()`) → wraps with FSDP2 `fully_shard()` → creates optimizer.

### Tensor Parallelism Plans

Defined in `nemo_rl/models/dtensor/parallelize.py`. Each plan maps layers to `ColwiseParallel` (splits output dim: Q/K/V, gate/up proj, lm_head) or `RowwiseParallel` (splits input dim: O proj, down proj, embed). Supported families: Llama, Qwen2/3, Gemma3, Mistral3, SmolVLM, LLaVA variants, Llama4.

When **Sequence Parallelism** is enabled, the plan adds `SequenceParallel()` annotations and `Shard(1)` outputs.

### FSDP2 Sharding

`fully_shard()` wraps each transformer layer — parameters sharded across DP ranks, all-gathered on-demand during forward/backward, re-sharded after. Per-GPU memory proportional to `1/DP_size`. Supports mixed precision, CPU offload, and activation checkpointing.

### Training Step

`Policy.train()` shards data via `BatchedDataDict.shard_by_batch_size()` → dispatches to workers → each worker runs micro-batch gradient accumulation (forward → loss → backward → FSDP2 gradient all-reduce → clip → optimizer step) → aggregates metrics.

### Logprob Computation

Shards data across DP ranks → forward pass with `torch.no_grad()` → returns `[batch_size, sequence_length]` logprobs. V1 uses `unshard_fsdp2_model()` context manager for inference efficiency.

---

## Weight Refitting

After training, updated weights must reach the generation engine. Two mechanisms:

- **IPC/ZMQ (colocated):** Training workers create CUDA IPC handles, send via ZMQ to vLLM on the same GPU (zero-copy).
- **NCCL broadcast (dedicated):** `StatelessProcessGroup` bridges training and vLLM ranks.

> See [distributed-infrastructure.md](distributed-infrastructure.md#how-components-connect) for the full workflow diagrams.

---

## LoRA Support (V2 Only)

```yaml
policy:
  dtensor_cfg:
    _v2: true
    lora_cfg:
      enabled: true
      dim: 8
      alpha: 32
      match_all_linear: true
      use_triton: true    # Triton kernels — incompatible with TP > 1
```

Uses `LinearLoRA` modules from `nemo_automodel`. During checkpoint saving, adapters are merged back into base weights via `dtensor_params_generator()`.

**Constraints:** Triton LoRA incompatible with `tensor_parallel_size > 1`. Use `use_triton: false` for TP > 1 (slower but works).

---

## Context Parallelism

Splits long sequences across ranks using ring attention.

```yaml
policy:
  dtensor_cfg:
    context_parallel_size: 2
```

Padding requirement: `pad_multiple = cp_size * 2 * tp_size`. Not compatible with SP in DTensor.

> See [distributed-infrastructure.md](distributed-infrastructure.md#context-parallelism-cp) for zigzag chunking and load balancing details.

---

## Parallelism Layout

`Policy` creates a `NamedSharding` mapping ranks to `[PP=1, DP, CP, TP]`:

```
8 GPUs, TP=2, CP=1 → Layout [1, 4, 1, 2]: PP=1, DP=4, CP=1, TP=2
  Data sharded across 4 DP groups, each with 2 TP ranks
```

> See [distributed-infrastructure.md](distributed-infrastructure.md#namedsharding) for the full API.

---

## Key Files

| File | Role |
|------|------|
| `nemo_rl/models/policy/lm_policy.py` | `Policy` -- orchestrates workers, shards data |
| `nemo_rl/models/policy/workers/dtensor_policy_worker.py` | V1 worker |
| `nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py` | V2 worker (LoRA) |
| `nemo_rl/models/dtensor/parallelize.py` | TP plans, FSDP2 wrapping |
| `nemo_rl/models/policy/workers/base_policy_worker.py` | Shared: ZMQ, collectives, reference logprobs |

---

## Configuration Reference

```yaml
policy:
  dtensor_cfg:
    _v2: true                        # Use V2 (default, required for LoRA)
    enabled: true
    tensor_parallel_size: 1
    context_parallel_size: 1
    sequence_parallel: false         # Requires TP > 1; incompatible with CP
    activation_checkpointing: false
    cpu_offload: false               # Multi-GPU only (FSDP sharding required)
    env_vars: {}
    lora_cfg:                        # V2 only
      enabled: false
      target_modules: []
      match_all_linear: true
      dim: 8
      alpha: 32
      dropout: 0.0
      use_triton: true               # Incompatible with TP > 1
```

**Not supported in DTensor:** Pipeline Parallelism (PP always 1), FP8, MoE. Use [Megatron](megatron-backend.md) for these.

# Distributed Infrastructure

> **TL;DR:** NeMo RL uses Ray for distributed orchestration, NCCL for GPU communication, and `NamedSharding` + `BatchedDataDict` for data distribution. This document is the authoritative reference for parallelism dimensions, weight refitting, and the colocation lifecycle.

**Related documents:**
- [Framework Overview](overview.md) -- architecture and terminology
- [DTensor Backend](dtensor-backend.md) -- uses this infrastructure for training
- [Megatron Backend](megatron-backend.md) -- uses this infrastructure for training
- [Generation Backends](generation-backends.md) -- uses this infrastructure for inference

---

## Glossary

| Term | Definition |
|------|-----------|
| **Rank** | Unique integer ID (0, 1, ...) for each GPU worker in the distributed system. |
| **World size** | Total GPU workers = `gpus_per_node * num_nodes`. |
| **Bundle** | Ray resource unit: 1 GPU + N CPUs (N = `max_colocated_worker_groups`). |
| **Placement group** | Ray abstraction grouping bundles. Per-node (PACK) or unified (cross-node). |
| **Colocation** | Training and generation share GPUs. One sleeps while the other runs. Opposite: dedicated mode. |
| **Weight refitting** | Transferring updated weights from training to generation backend. Uses IPC/ZMQ (same-GPU) or NCCL broadcast (cross-GPU). |
| **IPC** | CUDA IPC memory handles for zero-copy GPU tensor sharing between processes on the same GPU. |
| **ZMQ** | Lightweight messaging for tensor metadata during colocated weight refitting. Addresses: `ipc:///tmp/{GPU_UUID}.sock`. |
| **NCCL** | NVIDIA Collective Communications Library. GPU-to-GPU broadcast, all-reduce, etc. |
| **SPMD** | Single Program, Multiple Data. All workers run the same code on different data shards. |
| **Tied worker group** | Workers forming one logical unit for model parallelism (e.g., TP=2: ranks [0,1]). Only rank 0 handles data I/O. |
| **DP group** | Workers each holding a complete model copy, processing different data shards. Gradients all-reduced within. |
| **Ray actor** | Stateful Python object in its own process. Each policy/generation worker is a Ray actor with one GPU. |
| **DeviceMesh** | PyTorch abstraction mapping ranks to a multi-dimensional grid (DP, TP, CP axes). |
| **TCPStore** | Distributed key-value store for NCCL communicator initialization. |
| **StatelessProcessGroup** | Standalone NCCL communicator bridging training and generation workers (separate `torch.distributed` worlds). |

---

## Architecture Overview

```
Entry Point (run_grpo.py, run_sft.py, etc.)
  │
  ├── init_ray()              # Initialize Ray cluster
  ├── RayVirtualCluster       # GPU allocation via placement groups
  │     └── PlacementGroup(s)
  ├── Policy (lm_policy.py)   # Training + generation orchestrator
  │     ├── RayWorkerGroup → DTensorPolicyWorker / MegatronPolicyWorker
  │     └── NamedSharding     # Parallelism axis layout
  └── VllmGeneration          # Generation orchestrator
        └── RayWorkerGroup → VllmGenerationWorker
```

---

## Ray Initialization

`init_ray()` (`virtual_cluster.py`) attaches to an existing Ray cluster or starts a new local one. It uses `CUDA_VISIBLE_DEVICES`-based tags to determine cluster reusability.

---

## RayVirtualCluster

`RayVirtualCluster` creates Ray placement groups that reserve GPUs. Workers are scheduled onto these placements.

| Strategy | When Used | Behavior |
|----------|-----------|----------|
| Per-node (`PACK`) | Default | One PG per node, bundles on same machine |
| Unified | `model_parallel_size > gpus_per_node` | Single PG across all nodes |

Each **bundle** = 1 GPU + N CPUs (N = `max_colocated_worker_groups`). With colocation, the extra CPUs allow both training and generation workers on the same GPU.

```
Example: 2 nodes, 4 GPUs each, colocated (max_colocated_worker_groups=2)

  Bundle: {"CPU": 2, "GPU": 1}
  PG-0 (Node 0): 4 bundles → 4 GPUs
  PG-1 (Node 1): 4 bundles → 4 GPUs
  Training workers:   8 DTensorPolicyWorkers (ranks 0-7)
  Generation workers: 8 VllmGenerationWorkers, colocated on same bundles
```

---

## RayWorkerGroup

`RayWorkerGroup` (`worker_groups.py`) manages Ray actors that execute SPMD workloads. It handles worker creation, data distribution, and result collection.

### Tied Worker Groups

For tensor/pipeline parallelism, multiple bundles form a **tied group**. Only rank 0 of each group handles data I/O; others participate via NCCL collectives.

```
8 GPUs, TP=2 → 4 tied groups of 2 workers each
  When get_logprobs() called with 64 samples:
  1. shard_by_batch_size(dp_size=4) → 4 shards of 16
  2. Each tied group gets one shard (replicated to both TP ranks)
  3. Results collected from ranks [0, 2, 4, 6] only
```

### Data Distribution Methods

| Method | Pattern | Use Case |
|--------|---------|----------|
| `run_all_workers_single_data` | Same data to all workers | Init, shutdown, weight sync |
| `run_all_workers_sharded_data` | Different shard per DP group | Training, logprobs, generation |
| `run_all_workers_multiple_data` | Different kwargs per DP group | Collective init |

The most common pattern uses `NamedSharding` to shard along `data_parallel` and replicate on `tensor_parallel`, `context_parallel`, `pipeline_parallel`.

---

## Parallelism Dimensions

NeMo RL supports six parallelism dimensions. They compose multiplicatively:

```
world_size = DP * TP * PP * CP
DP = world_size / (TP * PP * CP)    # DP is derived, not configured directly
```

EP subdivides DP. SP is a modifier on TP (same ranks, different activation layout).

### Quick Reference

| Dimension | What It Splits | Use When | Typical Range | Comm Cost | Backend |
|-----------|---------------|----------|--------------|-----------|---------|
| **DP** (Data) | Training mini-batch | More throughput / larger batch | 1-256+ | Low (FSDP2 overlaps) | All |
| **TP** (Tensor) | Weight matrices within layers | Single layer too large for 1 GPU | 1-8 (within node) | High (NVLink) | All |
| **PP** (Pipeline) | Model layers across stages | Full model doesn't fit with TP | 2-16 | Medium (bubbles) | Megatron only |
| **CP** (Context) | Sequence dimension | Sequences too long for 1 GPU | 2-8 | Medium (ring attn) | DTensor + Megatron |
| **EP** (Expert) | MoE experts across ranks | Too many experts per GPU | 4-64 | Medium (All-to-All) | Megatron + Automodel |
| **SP** (Sequence) | Activations between TP layers | Activation memory too high | on/off (TP ranks) | Same as TP | DTensor + Megatron |

### Data Parallelism (DP)

Splits the mini-batch; each DP group holds a complete model copy. With FSDP2, parameters are also sharded across DP ranks (all-gathered on-demand), reducing per-GPU memory by 1/DP. DP is inferred: `DP = world_size / (TP * PP * CP)`.

### Tensor Parallelism (TP)

Splits individual weight matrices. `ColwiseParallel` splits output dimension (Q/K/V, gate/up proj, lm_head); `RowwiseParallel` splits input dimension (O proj, down proj, embed). Row-wise results are AllReduced. Requires fast NVLink — keep TP within a node.

### Pipeline Parallelism (PP)

Splits model layers across sequential stages. Uses Megatron's 1F1B schedule (one forward one backward, interleaved micro-batches). Supports unbalanced stages via `num_layers_in_first/last_pipeline_stage`. **Megatron only** — DTensor hardcodes PP=1.

### Context Parallelism (CP)

Splits the sequence dimension for long-context training. Uses ring attention with zigzag load-balanced chunking. Padding requirement: sequences must be padded to `CP * 2 * TP` tokens. Not compatible with SP in DTensor.

### Expert Parallelism (EP)

Distributes MoE experts across ranks. Core primitive is All-to-All (tokens routed to expert-owning rank, processed, routed back). EP subdivides DP — with 8 GPUs and EP=4, each DP group of 4 GPUs distributes experts internally.

### Sequence Parallelism (SP)

Shards activations along the sequence dimension between TP-parallel layers. Replaces AllReduce with ReduceScatter + AllGather (same total volume, lower peak memory). Requires TP > 1. Not compatible with CP in DTensor.

### Composing Dimensions: Worked Example

```
32 GPUs, 4 nodes (8 GPUs/node), TP=4, PP=2, CP=1, SP=true → DP=4

NamedSharding: [2, 4, 1, 4] → (PP, DP, CP, TP)
  Ranks  0- 3: PP stage 0, DP group 0, TP 0-3 (Node 0, first 4 GPUs)
  Ranks  4- 7: PP stage 0, DP group 1, TP 0-3 (Node 0, last 4 GPUs)
  ...
  Ranks 28-31: PP stage 1, DP group 3, TP 0-3 (Node 3)

Training step (batch=64): shard to 4 DP groups of 16 → replicate to TP/PP ranks
  → PP stages: 1F1B schedule → TP AllReduce + FSDP2 ReduceScatter → loss broadcast
```

---

## NamedSharding

`NamedSharding` (`named_sharding.py`) maps a flat list of GPU ranks to a multi-dimensional parallelism layout with named axes.

```python
# 8 GPUs: PP=1, DP=2, CP=1, TP=4
sharding = NamedSharding(
    layout=np.arange(8).reshape(1, 2, 1, 4),
    names=["pipeline_parallel", "data_parallel", "context_parallel", "tensor_parallel"],
)
sharding.get_axis_size("data_parallel")  # → 2
sharding.get_ranks_by_coord(data_parallel=0)  # → [0, 1, 2, 3]
```

Used by Policy (data sharding), RayWorkerGroup (tied group mapping), and VllmGeneration (generation sharding).

---

## BatchedDataDict

`BatchedDataDict` (`batched_data_dict.py`) is the core data container (`dict[str, Tensor | PackedTensor | list]`) with distributed operations.

| Method | Purpose |
|--------|---------|
| `shard_by_batch_size(dp_size, ...)` | Split across DP groups (even, dynamic, or packed) |
| `from_batches(list[dict])` | Combine worker results (pad and stack) |
| `reorder_data(indices)` | Restore original ordering after dynamic batching |

Supports **dynamic batching** (sort by length, group to minimize padding) and **sequence packing** (bin-pack multiple sequences into one slot using `modified_first_fit_decreasing`).

---

## StatelessProcessGroup (NCCL)

Training and generation workers run in separate `torch.distributed` worlds. `StatelessProcessGroup` (`stateless_process_group.py`) creates an independent NCCL communicator bridging them — rank 0 generates a NCCL `UniqueId` via `TCPStore`, all ranks initialize a communicator, then training rank 0 broadcasts parameters.

---

## PY_EXECUTABLES

Different components use different Python environments via Ray's `runtime_env`:

```python
class PY_EXECUTABLES:
    BASE = f"uv run --locked --directory {git_root}"
    VLLM = f"uv run --locked --extra vllm --directory {git_root}"
    FSDP = f"uv run --locked --extra fsdp --directory {git_root}"
    AUTOMODEL = f"uv run --locked --extra automodel --directory {git_root}"
    MCORE = f"uv run --locked --extra mcore --directory {git_root}"
    SGLANG = f"uv run --locked --extra sglang --directory {git_root}"
```

Worker-to-environment mapping is in `ray_actor_environment_registry.py`.

---

## Key Files

| File | Role |
|------|------|
| `nemo_rl/distributed/virtual_cluster.py` | `RayVirtualCluster`, `init_ray()`, `PY_EXECUTABLES` |
| `nemo_rl/distributed/worker_groups.py` | `RayWorkerGroup`, `RayWorkerBuilder`, `MultiWorkerFuture` |
| `nemo_rl/distributed/named_sharding.py` | `NamedSharding` -- N-dimensional rank layout |
| `nemo_rl/distributed/batched_data_dict.py` | `BatchedDataDict`, `SequencePackingArgs`, `DynamicBatchingArgs` |
| `nemo_rl/distributed/stateless_process_group.py` | `StatelessProcessGroup` -- standalone NCCL communication |
| `nemo_rl/distributed/ray_actor_environment_registry.py` | Maps worker types to Python environments |

---

## How Components Connect

### Colocated Workflow (Full GRPO Step)

```
  ┌─ GPU State: training model loaded ─────────────────────┐
  │  1. policy.offload_before_refit()                       │
  │     → Optimizer states moved to CPU                     │
  │  2. policy_generation.prepare_for_generation()          │
  │     → vLLM wake_up() → allocate GPU memory              │
  │  3. policy.stream_weights_via_ipc_zmq()                 │
  │     → Training sends weights via ZMQ IPC (zero-copy)    │
  │  4. policy.offload_after_refit()                        │
  │     → Training model offloaded further                  │
  ├─ GPU State: vLLM model loaded ─────────────────────────┤
  │  5. policy_generation.generate(prompts)                 │
  │  6. policy_generation.finish_generation()               │
  │     → vLLM sleep() → release GPU memory                 │
  ├─ GPU State: GPU mostly free ───────────────────────────┤
  │  7. policy.prepare_for_training()                       │
  │     → Training model + optimizer reloaded               │
  │  8. policy.train(data, loss_fn)                         │
  └─ GPU State: training model loaded (back to start) ─────┘
```

### Dedicated Workflow (Weight Sync)

```
1. StatelessProcessGroup created spanning all training + vLLM ranks
2. Training rank 0 broadcasts parameters via NCCL
3. vLLM ranks receive and load weights
```

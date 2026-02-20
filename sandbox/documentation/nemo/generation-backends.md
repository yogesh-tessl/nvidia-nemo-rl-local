# Generation Backends

> **Decision guide:** Use **vLLM** (default). Use SGLang only for experimental comparison — it conflicts with vllm/fsdp/automodel/mcore extras.

NeMo RL separates training from generation, using specialized inference engines (vLLM, SGLang) with PagedAttention, continuous batching, and KV cache management.

| Backend | Status | Weight Transfer | Communication |
|---------|--------|----------------|---------------|
| **vLLM** | Primary | IPC/ZMQ or NCCL broadcast | Direct Python API via Ray |
| **SGLang** | Experimental | HTTP API | HTTP API |

**Related documents:**
- [Distributed Infrastructure](distributed-infrastructure.md) -- weight refitting details, colocation lifecycle
- [DTensor Backend](dtensor-backend.md) / [Megatron Backend](megatron-backend.md) -- training backends that provide weights
- [Framework Overview](overview.md)

---

## vLLM Backend

### Architecture

```
VllmGeneration (orchestrator)
  └── RayWorkerGroup
        ├── VllmGenerationWorker (sync, one per DP group)
        │     └── vLLM LLMEngine + VllmInternalWorkerExtension (weight sync)
        └── VllmAsyncGenerationWorker (async alternative with HTTP server)
```

### Deployment Modes

#### Colocated (Default)

Training and generation share GPUs. vLLM `sleep()` releases GPU memory; `wake_up()` reallocates. Per GRPO step: offload training → wake vLLM → refit weights (IPC/ZMQ) → generate → sleep vLLM → reload training.

```yaml
policy:
  generation:
    colocated:
      enabled: true
```

Benefits: fewer GPUs. Tradeoff: training and generation serialized.

> See [distributed-infrastructure.md](distributed-infrastructure.md#how-components-connect) for the full colocation lifecycle diagram.

#### Dedicated

Separate GPU pools; can overlap training and generation. Weight transfer uses NCCL broadcast via `StatelessProcessGroup`.

```yaml
policy:
  generation:
    colocated:
      enabled: false
      resources:
        gpus_per_node: 2
        num_nodes: 1
cluster:
  gpus_per_node: 4    # 2 train + 2 generate
```

### Data Flow

`VllmGeneration.generate()` receives `BatchedDataDict` → shards across DP groups via `NamedSharding` → each worker runs `LLMEngine` → results combined via `from_batches()`.

### Parallelism

```yaml
policy:
  generation:
    vllm_cfg:
      tensor_parallel_size: 2
      pipeline_parallel_size: 1    # Requires async_engine=true
      expert_parallel_size: 1
```

### Weight Refitting

After training updates weights, the generation backend receives them:

- **Colocated (IPC/ZMQ):** Training worker creates CUDA IPC handles → sends via ZMQ (`ipc:///tmp/{GPU_UUID}.sock`) → vLLM reconstructs tensors (zero-copy) → `load_weights()`
- **Dedicated (NCCL):** `StatelessProcessGroup` bridges both worlds → training rank 0 broadcasts → vLLM ranks receive

> See [distributed-infrastructure.md](distributed-infrastructure.md#statelessprocessgroup-nccl) for `StatelessProcessGroup` details.

### Async Engine

Provides HTTP server for OpenAI-compatible API and non-blocking generation. Required for PP > 1.

```yaml
policy:
  generation:
    vllm_cfg:
      async_engine: true
```

### Sampling Configuration

```yaml
policy:
  generation:
    temperature: 1.0
    top_p: 1.0          # Values < 0.99 not supported (vLLM V1)
    top_k: null          # Values < 8000 not supported (vLLM V1)
    max_new_tokens: 512
    stop_token_ids: null
    stop_strings: null
```

---

## SGLang Backend

SGLang runs as an HTTP server, managing TP internally (NeMo RL doesn't create per-TP-rank workers).

| Aspect | vLLM | SGLang |
|--------|------|--------|
| TP management | NeMo RL creates worker groups | SGLang manages internally |
| Weight transfer | IPC/ZMQ or NCCL | HTTP API (`stream_weights_via_http`) |
| Config | `tensor_parallel_size`, `pipeline_parallel_size` | `gpus_per_server` |
| Dependency | `vllm` extra | `sglang` extra (conflicts with vllm/fsdp/automodel/mcore) |

```yaml
policy:
  generation:
    backend: "sglang"
    sglang_cfg:
      gpus_per_server: 2
```

---

## Generation Config Resolution

`configure_generation_config()` in entry point scripts:
1. Sets `model_name` from `policy.model_name`, `_pad_token_id` from tokenizer
2. Sets `load_format`: `"dummy"` (colocated — vLLM skips disk load) or `"auto"` (dedicated — loads from checkpoint)
3. Sets vLLM options (`skip_tokenizer_init`, `max_model_len`, etc.)

---

## Key Files

| File | Role |
|------|------|
| `nemo_rl/models/generation/vllm/vllm_generation.py` | `VllmGeneration` orchestrator |
| `nemo_rl/models/generation/vllm/vllm_worker.py` | Sync worker |
| `nemo_rl/models/generation/vllm/vllm_worker_async.py` | Async worker with HTTP server |
| `nemo_rl/models/generation/vllm/vllm_backend.py` | Weight sync mixin |
| `nemo_rl/models/generation/sglang/sglang_generation.py` | SGLang orchestrator |
| `nemo_rl/models/generation/interfaces.py` | `GenerationInterface` |

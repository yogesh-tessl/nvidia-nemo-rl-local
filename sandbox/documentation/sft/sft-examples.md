# SFT Running Examples and LoRA

> **Summary:** Practical SFT examples from basic runs to LoRA fine-tuning. Always run from the terminal, not an IDE (see [Troubleshooting](sft-troubleshooting.md#why-ide-runs-can-crash)).

**Related documents:**
- [SFT Parameters](sft-parameters.md) -- complete parameter reference
- [SFT Data Formats](sft-data-formats.md) -- input data format requirements
- [SFT Troubleshooting](sft-troubleshooting.md) -- OOM debugging

---

## Basic SFT Run

```bash
uv run examples/run_sft.py --config examples/configs/sft.yaml

# Disable wandb
uv run examples/run_sft.py --config examples/configs/sft.yaml logger.wandb_enabled=false

# Specific GPU
CUDA_VISIBLE_DEVICES=0 uv run examples/run_sft.py --config examples/configs/sft.yaml logger.wandb_enabled=false
```

---

## Minimal Resource Run (Single GPU)

```bash
uv run examples/run_sft.py \
    --config examples/configs/sft.yaml \
    logger.wandb_enabled=false logger.monitor_gpus=false \
    policy.train_global_batch_size=2 policy.train_micro_batch_size=1 \
    sft.max_num_epochs=1 sft.max_num_steps=10 \
    cluster.gpus_per_node=1 cluster.num_nodes=1 \
    data.train.use_preserving_dataset=false data.validation.use_preserving_dataset=false 2>&1 | tee tmp_train.log
```

---

## Custom Model

```bash
uv run examples/run_sft.py --config examples/configs/sft.yaml \
    policy.model_name=Qwen/Qwen2.5-0.5B-Instruct policy.optimizer.kwargs.lr=2e-5 logger.wandb_enabled=false
```

For Wordle model_dump data: pipeline reads `messages` (via `chat_key`) and `tools` (via `tool_key`), ignores all metadata fields. See [SFT Data Formats](sft-data-formats.md#fields-used-vs-ignored-wordle-model_dump-data) for the complete field reference.

---

## LoRA Fine-Tuning

### DTensor LoRA (default)

```bash
uv run examples/run_sft.py policy.dtensor_cfg.lora_cfg.enabled=true
```

Defaults: `dim=8`, `alpha=32`, `match_all_linear=true`, `use_triton=true`. Requires `_v2: true` (default). Triton incompatible with `tensor_parallel_size > 1`.

### Megatron LoRA

```bash
uv run examples/run_sft.py --config examples/configs/sft.yaml \
    policy.dtensor_cfg.enabled=false policy.megatron_cfg.enabled=true policy.megatron_cfg.peft.enabled=true
```

---

## Parameter Effect Examples

```bash
# Increase batch size (4x memory, fewer steps/epoch)
uv run examples/run_sft.py policy.train_global_batch_size=4

# Activation checkpointing (saves ~2-4 GB; negligible speed impact <1B, ~15-30% slower >7B)
uv run examples/run_sft.py policy.dtensor_cfg.activation_checkpointing=true

# Cap sequence length (long samples → loss_multiplier=0, reduces peak memory)
uv run examples/run_sft.py policy.max_total_sequence_length=2048

# Change learning rate (default 5e-6; Wordle uses 2e-5)
uv run examples/run_sft.py policy.optimizer.kwargs.lr=2e-5

# Sequence packing (eliminates padding waste; needs FlashAttention2; exclusive with dynamic batching)
uv run examples/run_sft.py policy.sequence_packing.enabled=true policy.dynamic_batching.enabled=false
```

---

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `CUDA_VISIBLE_DEVICES` | Control which GPUs Ray uses |
| `HF_HOME` | HuggingFace model cache |
| `NRL_FORCE_REBUILD_VENVS` | Force-rebuild worker venvs |
| `NEMO_RL_PY_EXECUTABLES_SYSTEM` | Use system Python for all workers |
| `WANDB_API_KEY` | WandB auth (or disable with `logger.wandb_enabled=false`) |
| `RAY_DEDUP_LOGS=0` | Show all Ray worker logs |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Reduce CUDA fragmentation |

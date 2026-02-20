# SFT Parameter Catalogue

> **Summary:** Complete reference for all SFT configuration parameters. Most users only need to change: `policy.model_name`, `data.train.data_path`, `sft.max_num_steps`, and `policy.optimizer.kwargs.lr`.

**Related documents:**
- [SFT Pipeline Architecture](sft-pipeline.md) -- how these parameters connect
- [SFT Examples](sft-examples.md) -- practical examples with overrides
- [SFT Troubleshooting](sft-troubleshooting.md) -- OOM debugging and memory controls

---

## 1. SFT Algorithm (`sft.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `max_num_steps` | int | 60 | Maximum training steps (across all epochs) |
| `max_num_epochs` | int | 1 | Maximum passes over training data |
| `val_period` | int | 10 | Validate every N steps |
| `val_batches` | int | 8 | Validation batches per run |
| `val_global_batch_size` | int | 32 | Validation batch size |
| `val_micro_batch_size` | int | 1 | Validation micro-batch size |
| `val_at_start` / `val_at_end` | bool | true / false | Validate at start/end |
| `seed` | int | 42 | Random seed |

Total steps = `min(max_num_epochs * len(dataloader), max_num_steps)`.

---

## 2. Policy Core (`policy.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `model_name` | str | `"meta-llama/Llama-3.2-1B"` | HuggingFace model ID |
| `train_global_batch_size` | int | 32 | Total samples per step; grad accum = GBS / (MBS * DP) |
| `train_micro_batch_size` | int | 1 | Samples per forward/backward per GPU |
| `max_total_sequence_length` | int | 1024 | Max sequence length (exceeding → `loss_multiplier=0`) |
| `precision` | str | `"bfloat16"` | Training precision |
| `max_grad_norm` | float | 1.0 | Gradient clipping |

---

## 3. Tokenizer (`policy.tokenizer.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `name` | str | `${policy.model_name}` | Tokenizer ID |
| `chat_template` | str/null | Jinja template | `"default"` = built-in; `null` = passthrough; or Jinja string/path |
| `chat_template_kwargs` | dict/null | null | Extra kwargs for `apply_chat_template()` |

---

## 4. Optimizer (`policy.optimizer.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `name` | str | `"torch.optim.AdamW"` | Optimizer class |
| `kwargs.lr` | float | 5e-6 | Learning rate |
| `kwargs.weight_decay` | float | 0.1 | Weight decay |
| `kwargs.betas` | [float, float] | [0.9, 0.98] | Adam betas |
| `kwargs.eps` | float | 1e-5 | Adam epsilon |

---

## 5. DTensor Backend (`policy.dtensor_cfg.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `_v2` | bool | true | V2 worker (required for LoRA) |
| `enabled` | bool | true | Enable DTensor/FSDP2 |
| `cpu_offload` | bool | false | Offload optimizer to CPU (**multi-GPU only**) |
| `activation_checkpointing` | bool | false | Recompute activations in backward |
| `sequence_parallel` | bool | false | Requires TP > 1 |
| `tensor_parallel_size` | int | 1 | TP ranks |
| `context_parallel_size` | int | 1 | CP ranks |

---

## 6. LoRA -- DTensor (`policy.dtensor_cfg.lora_cfg.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `enabled` | bool | false | Enable LoRA |
| `match_all_linear` | bool | true | Apply to all linear layers |
| `dim` | int | 8 | LoRA rank (typical: 4, 8, 16, 32, 64) |
| `alpha` | int | 32 | Scaling factor (effective LR mult = alpha/dim) |
| `dropout` | float | 0.0 | LoRA dropout |
| `use_triton` | bool | true | Triton kernels (incompatible with TP > 1) |
| `target_modules` / `exclude_modules` | list | `[]` | Module targeting (empty + `match_all_linear` = all) |

---

## 7-8. Megatron Backend and LoRA (`policy.megatron_cfg.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `enabled` | bool | false | Enable Megatron (mutually exclusive with DTensor) |
| `tensor_model_parallel_size` | int | 1 | TP |
| `pipeline_model_parallel_size` | int | 1 | PP |
| `context_parallel_size` | int | 1 | CP |
| `expert_model_parallel_size` | int | 1 | EP (MoE) |
| `activation_checkpointing` | bool | false | Recompute activations |
| `apply_rope_fusion` | bool | true | ~20% speedup with sequence packing |
| `peft.enabled` | bool | false | LoRA via Megatron |
| `peft.dim` / `peft.alpha` | int | 8 / 32 | LoRA rank/scaling |
| `optimizer.lr` | float | 5e-6 | Learning rate |
| `optimizer.use_distributed_optimizer` | bool | true | Shard optimizer across DP |

---

## 9-10. Megatron Optimizer and Scheduler

See `policy.megatron_cfg.optimizer.*` for Adam params, distributed optimizer, CPU offload. See `policy.megatron_cfg.scheduler.*` for LR warmup/decay.

---

## 11-12. Dynamic Batching and Sequence Packing (`policy.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `dynamic_batching.enabled` | bool | false | Group sequences by length |
| `sequence_packing.enabled` | bool | false | Bin-pack sequences (needs FlashAttention2) |
| `*.train_mb_tokens` | int | seq_len * MBS | Target tokens per micro-batch |

Mutually exclusive. Sequence packing requires FlashAttention2.

---

## 13-14. Data (`data.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `max_input_seq_length` | int | `${policy.max_total_sequence_length}` | Max input length |
| `add_bos` / `add_eos` | bool | true / true | BOS/EOS tokens |
| `shuffle` | bool | true | Shuffle training data |
| `train.dataset_name` | str | `"squad"` | DATASET_REGISTRY key |
| `train.data_path` | str | -- | Path to JSONL or HF dataset |
| `train.chat_key` / `tool_key` | str | `"messages"` / `"tools"` | Field names (openai_format) |
| `train.use_preserving_dataset` | bool | false | Preserve heterogeneous schemas (tool data) |
| `default.processor` | str | `"sft_processor"` | PROCESSOR_REGISTRY key |

---

## 15-17. Logger, Checkpointing, Cluster

| Section | Key Parameters |
|---------|---------------|
| `logger.*` | `wandb_enabled`, `tensorboard_enabled`, `monitor_gpus`, `wandb.project/name` |
| `checkpointing.*` | `checkpoint_dir`, `save_period`, `metric_name="val:val_loss"`, `keep_top_k=3` |
| `cluster.*` | `gpus_per_node=1`, `num_nodes=1` |

---

## Parameter Impact Matrix

### Memory Controls

| Parameter | Memory Saved | Trade-off |
|-----------|-------------|-----------|
| `activation_checkpointing=true` | ~2-4 GB | Negligible <1B; ~15-30% slower >7B |
| `cpu_offload=true` | ~2 GB (optimizer) | Multi-GPU only |
| `lora_cfg.enabled=true` | Drastic (few % trainable params) | Reduced capacity |
| `max_total_sequence_length` ↓ | Reduces logits tensor | Long samples get zero loss |
| `train_micro_batch_size=1` | Minimum peak activation | Already the floor |

### Speed/Quality Controls

| Parameter | Speed | Quality | Mechanism |
|-----------|:---:|:---:|-------|
| `train_global_batch_size` ↑ | ++ | + | Larger effective batch |
| `lora_cfg.dim` ↑ | + | ++ | More capacity, more params |
| `optimizer.lr` | + | ++ | Too high = instability |
| `sequence_packing.enabled` | ++ | -- | Eliminates padding waste |
| `tensor_parallel_size` ↑ | + | -- | Splits model across GPUs |

Legend: `++` = large positive, `+` = moderate positive, `--` = no impact, `-` = moderate negative

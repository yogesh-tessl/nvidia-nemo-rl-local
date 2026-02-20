# SFT Troubleshooting and Debugging

> **Summary:** Common SFT issues: CUDA OOM (fix with activation checkpointing first), log interpretation, stale checkpoints, and hardware requirements.

**Related documents:**
- [SFT Parameters](sft-parameters.md) -- memory-related parameters
- [SFT Examples](sft-examples.md) -- resource reduction settings

---

## CUDA Out of Memory

The most common OOM site is `log_softmax` over `[batch_size, seq_len, vocab_size]`. Large vocabularies (Qwen2.5: 151,936 tokens) and long sequences amplify this.

### GPU Memory Breakdown (Qwen2.5-0.5B, bf16, single GPU)

| Component | Approx. Size |
|-----------|-------------|
| Model weights | ~1 GB |
| AdamW optimizer states | ~2 GB |
| Activations (forward pass) | ~4-6 GB (varies with seq length) |
| Logits + log_softmax peak | ~1.5 GB |

### Fixes (priority order)

**1. Activation checkpointing** (most impactful, saves ~2-4 GB):
```bash
policy.dtensor_cfg.activation_checkpointing=true
```
Negligible speed impact <1B; ~15-30% slower >7B.

**2. CPU offload** (saves ~2 GB optimizer states, **multi-GPU only**):
```bash
policy.dtensor_cfg.cpu_offload=true
```

**3. Reduce CUDA fragmentation:**
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run examples/run_sft.py ...
```

**4. Cap sequence length** (masks long outliers):
```bash
policy.max_total_sequence_length=2048
```

### Full example (~12 GB GPU)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run examples/run_sft.py --config examples/configs/sft.yaml \
    logger.wandb_enabled=false logger.monitor_gpus=false \
    policy.train_global_batch_size=1 policy.train_micro_batch_size=1 \
    policy.dtensor_cfg.activation_checkpointing=true \
    sft.max_num_epochs=1 sft.max_num_steps=10 \
    cluster.gpus_per_node=1 cluster.num_nodes=1 \
    data.train.use_preserving_dataset=false data.validation.use_preserving_dataset=false
```

---

## Memory Controls Summary

| Control | Effect | Constraint |
|---------|--------|-----------|
| `activation_checkpointing=true` | ~2-4 GB saved | ~15-30% slower for >7B |
| `cpu_offload=true` | ~2 GB saved | Multi-GPU only |
| `max_total_sequence_length` ↓ | Caps peak memory | Long samples get zero loss |
| `train_micro_batch_size=1` | Minimum activation memory | Already the floor |
| `sequence_packing.enabled=true` | Eliminates padding | Needs FlashAttention2 |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Reduces fragmentation | Negligible overhead |

---

## Understanding Training Logs

Normal step output:
```
========================= Step 3/6 =========================
▶ Taking a training step...
📊 Training Results:  • Loss: 1.1379  • Training FLOPS: 8.45 TFLOPS
⏱️  Total step time: 0.41s
```

**Conversation dumps** (turn-by-turn tokenization) come from debug prints in `llm_message_utils.py` — only the first sample per worker, then stops. **Missing logs** may be due to `RAY_DEDUP_LOGS=1` (default) suppressing duplicates. Set `RAY_DEDUP_LOGS=0` to see all.

---

## Stale Checkpoints After Config Changes

Changes to model/optimizer structure (e.g., enabling `activation_checkpointing`) make old checkpoints incompatible:

```
RuntimeError: Missing key in checkpoint state_dict: optim.state...
```

Fix: use a fresh `checkpointing.checkpoint_dir`.

---

## Harmless Warnings

| Warning | Impact |
|---------|--------|
| `Transformer Engine: could not find the shared object file` | None (TE only needed for FP8) |
| `Falling back to local implementations of multi_tensor_applier` | Negligible perf difference |
| `grouped_gemm is not available` | Only needed for MoE |
| `Error getting theoretical flops: Unknown device name` | TFLOPS metric inaccurate, training unaffected |
| `torch_dtype is deprecated` | Cosmetic |

---

## Hardware Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | 1x NVIDIA with CUDA | 1x with 16+ GB VRAM |
| RAM | 32 GB | 64+ GB |
| Disk | 20 GB free | 50+ GB |

**NeMo RL requires a GPU.** Without one, the process hangs waiting for placement groups and eventually fails with `ResourceInsufficientError`.

### Why IDE Runs Can Crash

Ray claims all system memory/CPUs, creates worker venvs, downloads models, and loads weights — combined 16-32+ GB RAM. Added to IDE overhead (2-4 GB), this can exhaust memory. **Always run from the terminal.**

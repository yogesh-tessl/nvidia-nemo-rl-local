# Experiment Journey: GRPO Dialog Training — Full Log

**Model**: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
**Task**: Car sales dialog with tool calling (Patronus Gym)
**Infrastructure**: 8x H100 80GB, bare metal, CUDA 12.8
**Branch**: `yoshinari/grpo-dialog-v3-lora-refit-fix` on `patronus-ai/nvidia-nemo-rl`

## Phase 1: Getting Training to Work (Apr 6-8)

### Run 1: Qwen3-4B full FT, 16K, sync GRPO
- **145 steps completed** — first successful full run
- Reward: flat 0.0 (binary AND reward, zero gradient signal)
- wandb: https://wandb.ai/patronusai/grpo-dialog/runs/zv1jpta4
- Key finding: Model generates tool call XML but tools never executed (no tool parser)

### Breakthrough: Tool parser discovery
- Enabled `qwen3_coder` tool parser → tools actually execute
- Switched from binary AND reward to mean of 3 checks → partial credit
- Switched to async GRPO per NVIDIA recommendation

### Smoke test 2: Nemotron 4B, full FT, 16K, tool parser, no reasoning parser
- 10 steps, mean reward **0.590**, 646 tool calls
- wandb: https://wandb.ai/patronusai/grpo-dialog/runs/n2js616q
- Config: `grpo_dialog_working_no_reasoning_parser.yaml`

### Smoke test 3: + reasoning parser (nano_v3)
- 10 steps, mean reward **0.641**, 1244 tool calls
- wandb: https://wandb.ai/patronusai/grpo-dialog/runs/5z85pqzz
- Config: `grpo_dialog_working_with_reasoning_parser_smoke.yaml`

## Phase 2: The 16K Wall (Apr 8-9)

### Run 2: Full training, 16K, full FT, async GRPO
- 16 steps completed, then **stalled at step 17**
- Dialogs growing to exactly 16,385 tokens — 1 over limit
- Async buffer starved — generation retries forever on overflowing dialogs
- Training rewards: 0.45-0.80 (oscillating, partial signal)
- Validation at step 10: 0.437 on hard test set
- wandb: https://wandb.ai/patronusai/grpo-dialog/runs/eenffnml
- Results: `results/grpo-dialog-v2-stalled-step17-20260409/`

## Phase 3: Breaking the 16K Wall with LoRA (Apr 9)

### Smoke test 4: LoRA rank 16 + 32K — BEST results
- 8 steps before vLLM engine crash
- Mean reward: **0.839**, 30/168 **perfect (1.0) scores**
- Action call mean: 0.661 (65% of tool chain correct)
- 1233 tool calls executed
- wandb: https://wandb.ai/patronusai/grpo-dialog/runs/31nxj1q2

### vLLM crash investigation
- Engine dies silently after ~10 weight refits (async GRPO syncs updated weights to vLLM)
- Full 4B state dict transferred on every refit even though LoRA only modifies 33M params
- Tried: gpu_memory_util 0.6-0.9, max_num_seqs 8-16, TP=2 (NCCL fail), CP=2 (SDPA not supported by NemotronH), FP8 KV cache (NeMo-RL blocks it)
- Attempted LoRA-only refit fix: prevented crashes but broke tool calling (partial weight updates confuse vLLM's load_weights)

## Phase 4: Crash-Restart Strategy (Apr 10)

### Current approach
- LoRA + 24K + async GRPO + full weight refit
- `save_period: 5`, `save_optimizer: false` (enables clean resume)
- When vLLM crashes (~step 10-15), restart from last checkpoint
- Model weights carry forward, optimizer reinitializes (cold start, minor impact with constant LR)

### Run 3 (segment 1): Fresh start
- 15 steps before crash, checkpoints at step 5 and step 10
- Mean reward: 0.813, 29/216 perfect, 1475 tool calls
- wandb: (part of multi-segment run)

### Run 3 (segment 2): Resumed from step 10 checkpoint — CURRENTLY RUNNING
- At step 15 and counting
- Mean reward: 0.799, 10/96 perfect so far
- Tool calls working, model producing good rollouts from resumed weights
- wandb: latest run

## Current Config

```yaml
Model: Nemotron-3-Nano-4B-BF16 (LoRA rank 16, alpha 32, use_triton=false)
Algorithm: Async GRPO (trajectory_age=2, importance_sampling=true)
Reward: mean(stop_signal, action_call, db_check)
LR: 2.81e-6 (constant, AdamW)
Batch: 24 (3 prompts × 8 gens/group)
Max seq length: 24576
Max dialog turns: 12
User model: gpt-4o (temperature=0)
Tool parser: qwen3_coder
Reasoning parser: nano_v3
GPUs: 2 vLLM (TP=1, 0.85 util, max_num_seqs=16) + 6 training (FSDP)
Activation checkpointing: on
force_hf: true
save_period: 5, save_optimizer: false, keep_top_k: 10
Val period: 25, val set: 24 tasks (car_sales_val_small.jsonl)
Train: 70 tasks (easy + 45% medium)
```

## Key Learnings

1. **Tool parser is essential** — without `qwen3_coder`, 0/3000 tool calls executed
2. **Mean reward >> binary AND** — binary gave zero gradient across 2384 samples
3. **LoRA enables longer contexts** — 10GB training GPU vs 68GB full FT
4. **vLLM refit is the bottleneck** — crashes after ~10-15 full weight transfers
5. **Crash-restart works** — `save_optimizer: false` enables clean LoRA checkpoint resume
6. **NemotronH limitations** — no SDPA (blocks CP), no FP8 KV in NeMo-RL, NCCL issues with TP=2 in Ray

## Open Issues for NVIDIA

1. vLLM weight refit memory leak/fragmentation causing engine death after ~10-15 cycles
2. LoRA-only partial weight refit breaks tool calling (vLLM load_weights expects full state dict)
3. FP8 KV cache assertion blocks BF16 model usage (vLLM itself supports it)
4. Non-contiguous token assertion with reasoning parser (we patched to warn+skip)
5. Non-monotonic trajectory assertion with tool parser (we patched to warn+skip)

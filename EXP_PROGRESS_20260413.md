# GRPO Dialog Training Progress — Full Experiment Log (Apr 10-13, 2026)

**Model**: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16, LoRA rank 16, alpha 32
**Task**: Car sales dialog with tool calling (Patronus Gym)
**Infrastructure**: 8x H100 80GB (2 vLLM + 6 FSDP training), bare metal, CUDA 12.8
**Branch**: `yoshinari/grpo-dialog-v3-lora-refit-fix` on `patronus-ai/nvidia-nemo-rl-local`

## Summary

250+ training steps across 8 experiments, testing reward functions, data mixes, SFT warmup, and cross-domain training. Best validation: 0.579 mean on 24 held-out tasks (8 medium, 16 hard). Zero validation perfects across all experiments.

## Experiment Timeline

### Experiment 1: Mean reward, easy+medium data (steps 1-130)

**Config**: mean(stop_signal, action_call, db_check), LR 2.71→2.58e-6 (gentle cosine decay across restarts), v2 data (70 tasks: 31 easy + 39 medium), then v3 data (95 tasks: +25 hard added at step 50)

**Training**: Stable at ~0.74 avg, peaks above 0.93. Regular perfects (up to 10/24 per step). Steps 1-50 on easy+medium only, steps 51-130 with 25 hard tasks added.

**Validation** (mean reward):
```
Step 25:  0.562
Step 50:  0.568
Step 75:  0.579  ← our best
Step 100: 0.561
Step 125: 0.544
```

Val peaked at step 75 then declined — model overfitting to training distribution.

### Experiment 2: (min*2+mean)/3 reward from step 75 (steps 75-130)

**Hypothesis**: Mean reward allows "pass 2/3 checks and coast" (0.67 reward). Harsher min-weighted reward will push model to fix weakest check.

**Result**: Training adapted well — 10 perfects/step at peaks (steps 91, 110, 117). But val dropped to 0.245-0.254. Reward was too harsh — rollouts passing 2/3 checks got only 0.22 reward, crushing gradient signal for hard tasks.

### Experiment 3: (min+mean)/2 reward from step 75 (steps 75-150)

**Hypothesis**: More balanced than exp 2 — 2/3 pass → 0.33 reward.

**Result**: Training stabilized at ~0.58 avg. Val improved slightly (0.305→0.327) but estimated mean-equivalent ~0.49 — below baseline.

### Experiment 4: Cross-domain data + higher LR (steps 50-150)

**Config**: 130 tasks (95 car sales + 20 easy hotel concierge + 15 medium hotel concierge), (min+mean)/2 reward, LR 4.43e-6

**Hypothesis**: Cross-domain diversity forces general tool-calling patterns.

**Result**: Val flat at 0.31-0.33 range. Hotel concierge tasks didn't improve car sales val performance.

### Experiment 5: SFT warmup + mean reward (steps 0-80)

**Config**: 50 SFT steps on 553 perfect rollouts (self-distillation), then RL with mean reward, LR 3.5e-6, v3 data

**Hypothesis**: Supervised warmup on the model's own best outputs bootstraps correct patterns before RL.

**Result**: Training showed record perfects (13/24 at step 23, 10+ at multiple steps). But val unchanged — 0.561→0.574→0.554. SFT improves training efficiency but doesn't help generalization.

### Experiment 6: Near-binary reward + SFT warmup (running)

**Config**: (min*9+mean)/10 reward from SFT checkpoint, LR 3.5e-6, v3 data
- 3/3 pass → 1.0, 2/3 pass → 0.067, 1/3 pass → 0.033

**Hypothesis**: Eliminate partial credit entirely — only reward perfects. Combined with SFT warmup to give the model correct patterns to start from.

**Status**: Running, results pending.

## Diagnostic: Turn Limit

Bumped val max_turns from 12 to 20: only +0.013 on val (0.579→0.593). Turn limit is NOT the bottleneck.

~50% of val tasks hit max_turns=12. ~30% of training rollouts hit max_turns. Hard tasks use more turns but the model isn't failing because it runs out of turns — it's failing because it doesn't know the right tool chain.

## Validation Breakdown by Difficulty

Val set: 24 tasks (8 medium, 16 hard), zero overlap with training.

**Medium tasks (8)**:
- Top 3 essentially solved (0.94, 0.89, 0.89 — stable since step 25)
- Bottom 5 stuck at 0.48-0.56
- Mean: 0.646 → 0.673 → 0.669

**Hard tasks (16)**:
- No task above 0.67
- Clustered at 0.43-0.63
- Mean: 0.520 → 0.515 → 0.534

**Individual task movers** (step 25 → step 75):
- Improving: one task 0.08→0.47, another 0.42→0.54, another 0.78→0.89
- Declining: one task 0.63→0.53, another 0.59→0.52

## Bugs Found and Fixed

1. **Async dataloader exhaustion**: `AsyncTrajectoryCollector._collection_loop` iterated dataloader once (single epoch) and silently stopped. Fixed by wrapping in `while self.running and epoch < max_num_epochs`.

2. **Ray log disk exhaustion**: Stalled run filled 100GB /tmp with repeated log lines. Fixed with `RAY_ROTATION_MAX_BYTES=720MB`, `RAY_ROTATION_BACKUP_COUNT=3`, `RAY_TMPDIR=/workspace`.

3. **reward_details TypeError**: Adding extra metrics (mean_only, min_score) to `reward_details` dict broke the agent code that iterates over it expecting list-of-dicts. Fixed by moving metrics to `print()` logging only.

## SFT Self-Distillation Pipeline

Built end-to-end SFT warmup pipeline within NeMo-RL:
- Extract perfect rollouts from RL training data (token_ids + loss_mask)
- Decode to OpenAI messages format
- Run SFT with same LoRA config
- Bridge SFT checkpoint to GRPO format (adapted training_info.json)
- Resume RL from SFT checkpoint

Config: `patronus/scripts/envs/dialog/configs/sft_warmup.yaml`
Data: `patronus/scripts/envs/dialog/data/sft_perfect_rollouts.jsonl` (553 samples, 35.8 MB)

## Automated Infrastructure

- **auto_restart_training.sh**: Handles vLLM crash-restart cycle automatically — cleans Ray, verifies GPUs, restarts from latest checkpoint, logs rewards per segment.
- **compute_val_mean_reward.sh**: Post-hoc script to compute mean-only reward from REWARD_LOG lines in Ray worker logs.
- **REWARD_LOG printing**: Resource server prints per-check scores (mean_only, min, per_check) for comparability across reward functions.

## Key Config

```
Model: Nemotron-3-Nano-4B-BF16, LoRA rank 16, alpha 32
Algorithm: Async GRPO, trajectory_age=4, importance_sampling=true
Tool parser: qwen3_coder, Reasoning parser: nano_v3
Seq length: 24,576, Max turns: 12
User simulator: gpt-4o, temperature=0
GPUs: 2 vLLM (gpu_mem_util=0.85, max_num_seqs=16) + 6 training (FSDP)
Checkpointing: save_period=5, save_optimizer=false, keep_top_k=10
```

## Data Files (all checked in on branch)

```
patronus/scripts/envs/dialog/data/
├── car_sales_train_v2.jsonl          # 70 tasks (31 easy + 39 medium)
├── car_sales_train_v3.jsonl          # 95 tasks (+25 hard)
├── car_sales_hotel_train_v4.jsonl    # 130 tasks (+35 hotel concierge)
├── car_sales_val_small.jsonl         # 24 val tasks (8 medium + 16 hard)
├── car_sales_test_v2.jsonl           # 124 test tasks (48 medium + 76 hard)
└── sft_perfect_rollouts.jsonl        # 553 perfect rollouts for SFT warmup
```

## Open Questions

1. **Is 4B too small?** The model learns easy/medium patterns quickly but can't generalize to hard tasks. A larger model (30B) may have the capacity for more complex tool-calling reasoning chains.

2. **Distillation ceiling?** Nano 4B is distilled — its representations may have limited headroom for RL to explore novel strategies. An undistilled model might respond better to RL training.

3. **vLLM refit crash**: Still the main throughput bottleneck. LoRA-only partial refit would eliminate it but breaks tool calling in current vLLM.

# GRPO Dialog Training Progress — Apr 10-11, 2026

**Model**: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16, LoRA rank 16, alpha 32
**Task**: Car sales dialog with tool calling (Patronus Gym)
**Infrastructure**: 8x H100 80GB (2 vLLM + 6 FSDP training), bare metal, CUDA 12.8
**Branch**: `yoshinari/grpo-dialog-v3-lora-refit-fix` on `patronus-ai/nvidia-nemo-rl-local`

## Crash-Restart Log

vLLM's inference engine crashes after ~7-10 async weight refits (full 4B state dict transfer even though LoRA only modifies 33M params). We checkpoint every 5 steps with `save_optimizer: false` and restart from the latest checkpoint.

| Segment | Steps | Checkpoint | LR | Training Data | Notes |
|---------|-------|------------|-----|--------------|-------|
| 1 | 1→10 | step_5, step_10 | 2.71e-6 | v2 (70 easy+med) | First segment, stalled due to dataloader exhaustion bug |
| 2 | 10→20 | step_15, step_20 | 2.71e-6 | v2 (70 easy+med) | Epoch wrapping fix applied, clean run |
| 3 | 20→27 | step_25 | 2.63e-6 | v2 (70 easy+med) | Val@25 completed (0.562) |
| 4 | 25→35 | step_30, step_35 | 2.61e-6 | v2 (70 easy+med) | |
| 5 | 35→44 | step_40 | 2.59e-6 | v2 (70 easy+med) | Best segment — step 43 hit 0.931 mean, 6 perfects |
| 6 | 40→50 | step_45, step_50 | 2.59e-6 | v2 (70 easy+med) | Val@50 completed (0.568) |
| 7 | 50→60 | step_55, step_60 | 2.59e-6 | v3 (70 easy+med + 25 hard) | First segment with hard tasks in training |
| 8 | 60→69 | step_65 | 2.59e-6 | v3 (95 tasks) | |
| 9 | 65→75 | step_70, step_75 | 2.59e-6 | v3 (95 tasks) | Val@75 completed (0.579) |

## Training Reward Progress

Each step = 24 rollouts (3 prompts × 8 generations).

**Steps 1-50 (v2 data: 70 easy+medium tasks)**

| Step | Mean | Perfect | Step | Mean | Perfect | Step | Mean | Perfect |
|------|------|---------|------|------|---------|------|------|---------|
| 1 | 0.748 | 2 | 18 | 0.761 | 0 | 35 | 0.808 | 5 |
| 2 | 0.942 | 10 | 19 | 0.817 | 8 | 36 | 0.822 | 0 |
| 3 | 0.708 | 1 | 20 | 0.911 | 0 | 37 | 0.792 | 0 |
| 4 | 0.816 | 1 | 21 | 0.764 | 5 | 38 | 0.909 | 3 |
| 5 | 0.819 | 6 | 22 | 0.754 | 5 | 39 | 0.768 | 1 |
| 6 | 0.953 | 10 | 23 | 0.578 | 0 | 40 | 0.909 | 3 |
| 7 | 0.889 | 3 | 24 | 0.791 | 6 | 41 | 0.787 | 5 |
| 8 | 0.871 | 2 | 25 | 0.831 | 2 | 42 | 0.900 | 2 |
| 9 | 0.798 | 0 | 26 | 0.794 | 3 | 43 | 0.931 | 6 |
| 10 | 0.745 | 0 | 27 | 0.847 | 3 | 44 | 0.918 | 5 |
| 11 | 0.888 | 3 | 28 | 0.651 | 2 | 45 | 0.836 | 6 |
| 12 | 0.944 | 7 | 29 | 0.705 | 0 | 46 | 0.817 | 6 |
| 13 | 0.789 | 2 | 30 | 0.734 | 4 | 47 | 0.741 | 1 |
| 14 | 0.824 | 7 | 31 | 0.658 | 0 | 48 | 0.707 | 3 |
| 15 | 0.798 | 3 | 32 | 0.661 | 0 | 49 | 0.919 | 5 |
| 16 | 0.763 | 3 | 33 | 0.874 | 1 | 50 | 0.905 | 3 |
| 17 | 0.922 | 5 | 34 | 0.905 | 1 | | | |

**Steps 51-75 (v3 data: 70 easy+medium + 25 hard tasks)**

| Step | Mean | Perfect | Step | Mean | Perfect | Step | Mean | Perfect |
|------|------|---------|------|------|---------|------|------|---------|
| 51 | 0.664 | 0 | 59 | 0.764 | 0 | 67 | 0.646 | 0 |
| 52 | 0.722 | 1 | 60 | 0.584 | 1 | 68 | 0.933 | 5 |
| 53 | 0.659 | 3 | 61 | 0.812 | 1 | 69 | 0.647 | 2 |
| 54 | 0.797 | 1 | 62 | 0.687 | 5 | 70 | 0.796 | 4 |
| 55 | 0.866 | 4 | 63 | 0.810 | 4 | 71 | 0.773 | 0 |
| 56 | 0.599 | 2 | 64 | 0.916 | 1 | 72 | 0.673 | 0 |
| 57 | 0.777 | 3 | 65 | 0.713 | 5 | 73 | 0.903 | 2 |
| 58 | 0.708 | 2 | 66 | 0.809 | 5 | 74 | 0.694 | 2 |

Mean reward dropped ~10% after adding hard tasks at step 51 (expected — model is now seeing harder tasks). Peaks still reaching 0.93 (step 68). Perfects still occurring regularly.

## Validation Progress

Val set: 24 tasks from test split (8 medium, 17 hard, zero overlap with training). All domains car sales.

| Metric | Step 25 | Step 50 | Step 75 |
|--------|---------|---------|---------|
| Mean reward | 0.562 | 0.568 | 0.579 |
| Perfect (1.0) | 0 | 0 | 0 |
| >= 0.8 | 2 | 3 | 3 |
| 0.6-0.79 | 4 | 5 | 1 |
| 0.4-0.59 | 17 | 15 | 20 |
| 0.2-0.39 | 0 | 1 | 0 |
| < 0.2 | 1 | 0 | 0 |

**Step 25 sorted**: [0.94, 0.83, 0.78, 0.63, 0.63, 0.60, 0.59, 0.58, 0.57, 0.57, 0.56, 0.56, 0.54, 0.54, 0.54, 0.53, 0.52, 0.52, 0.52, 0.50, 0.48, 0.44, 0.42, 0.08]

**Step 50 sorted**: [0.94, 0.89, 0.89, 0.67, 0.62, 0.62, 0.62, 0.60, 0.59, 0.57, 0.56, 0.54, 0.52, 0.52, 0.52, 0.50, 0.48, 0.48, 0.48, 0.47, 0.46, 0.44, 0.43, 0.21]

**Step 75 sorted**: [0.94, 0.89, 0.89, 0.63, 0.59, 0.59, 0.58, 0.57, 0.56, 0.54, 0.54, 0.54, 0.54, 0.54, 0.53, 0.53, 0.52, 0.52, 0.52, 0.48, 0.48, 0.47, 0.47, 0.43]

Val mean is creeping up slowly (0.562 → 0.568 → 0.579). The top 3 tasks are stable (0.94, 0.89, 0.89). The bulk of tasks are stuck in 0.47-0.57 range. Bottom outlier improved (0.08 → 0.21 → 0.43).

## Turn Limit Analysis

Max dialog turns is 12 (= 24 messages). Rollouts hitting the turn limit can't complete their tool chains.

**Training rollouts hitting max turns:**

| Experiment | Steps | % Hit Max | Avg Turns | Data |
|------------|-------|-----------|-----------|------|
| exp_076 | 21-27 | 26% | 18.8 | v2 |
| exp_077 | 26-35 | 28% | 18.4 | v2 |
| exp_078 | 36-44 | 19% | 17.6 | v2 |
| exp_079 | 41-50 | 25% | 18.5 | v2 |
| exp_080 | 51-60 | 28% | 18.4 | v3 |
| exp_082 | 61-69 | 28% | 19.0 | v3 |
| exp_083 | 66-75 | 32% | 19.6 | v3 |

After adding hard tasks (v3), the % hitting max turns increased from ~25% to ~30-32% and avg turns rose from 18.4 to 19.6. Hard tasks need more turns.

**Validation**: ~50% of val tasks hit max turns at step 25, ~42% at step 50. Many hard val tasks may be failing simply because they run out of turns, not because the model doesn't know the right tool chain.

## Bugs Found and Fixed

1. **Async dataloader exhaustion** (fixed in this session): `AsyncTrajectoryCollector._collection_loop` iterated the dataloader once (single epoch) and silently stopped. Training stalled forever waiting for trajectories. Fixed by wrapping in `while self.running and epoch < max_num_epochs` loop. The sync GRPO path already had this via its outer epoch loop.

2. **Ray log disk exhaustion**: The stalled run wrote repeated "STALLING" log lines for ~7 hours, filling the 100GB `/tmp` overlay. Fixed by redirecting Ray temp to `/workspace` (`RAY_TMPDIR`) and adding log rotation (`RAY_ROTATION_MAX_BYTES=720MB`, `RAY_ROTATION_BACKUP_COUNT=3`).

3. **Ray session socket stale**: On restart, new Ray workers tried to connect to sockets from the dead session. Fixed by fully cleaning `/tmp/ray/` and `/workspace/yoshinari/tmp/ray/ray/` before each restart.

## Training Data

**v2** (steps 1-50): `car_sales_train_v2.jsonl` — 70 tasks (31 easy + 39 medium)
**v3** (steps 51+): `car_sales_train_v3.jsonl` — 95 tasks (31 easy + 39 medium + 25 hard)
- Hard tasks selected from 59 available (not in val, not in test overlap)
- Shuffled, zero overlap with val set

**Validation**: `car_sales_val_small.jsonl` — 24 tasks (8 medium + 17 hard, all from test split)
**Test (held out)**: `car_sales_test_v2.jsonl` — 124 tasks (48 medium + 76 hard)

**Available to add**:
- 40 medium tasks not in train_v3 or val
- 0 easy tasks (all 31 already in training)
- 34 hard tasks not in train_v3 or val (59 total minus 25 already added)

## Key Config

```
Model: Nemotron-3-Nano-4B-BF16, LoRA rank 16, alpha 32
Algorithm: Async GRPO, trajectory_age=4, importance_sampling=true
Reward: mean(stop_signal, action_call, db_check)
LR: 2.59e-6 (constant, gentle cosine-commensurate decay across restarts: 2.71 → 2.63 → 2.61 → 2.59)
Batch: 3 prompts × 8 generations = 24 rollouts/step
Max seq length: 24,576
Max dialog turns: 12
User simulator: gpt-4o, temperature=0
Tool parser: qwen3_coder, Reasoning parser: nano_v3
GPUs: 2 vLLM (gpu_mem_util=0.85, max_num_seqs=16) + 6 training (FSDP)
Checkpointing: save_period=5, save_optimizer=false, keep_top_k=10
Val: every 25 steps, 24 tasks
```

## Open Issues

1. **vLLM weight refit crash**: Full 4B state dict transfer for LoRA (only 33M params modified). Crashes after ~7-10 refits. Shared with NVIDIA — partial LoRA-only refit was attempted but broke tool calling (vLLM `load_weights` expects full state dict).

2. **Val plateau at ~0.57**: The bulk of hard val tasks score 0.47-0.57 and aren't moving. Possible causes:
   - Turn limit (max_turns=12): ~50% of val tasks hit the turn limit
   - Hard tasks need tool chain patterns not yet well-represented in training
   - Mean reward allows "pass 2/3 checks and coast" — model may not be pushed to nail all three

3. **Training reward oscillation**: Mean reward swings ±0.15 between steps. Likely caused by task difficulty variation in the batch (easy vs hard tasks sampled). Not necessarily problematic — peaks are consistently high.

## Next Steps

- Continue training from step 75 with v3 data
- Consider adding ~20 more medium tasks to training (40 available)
- Consider bumping max_turns for validation only to assess turn-limit impact
- Consider reward function change (min instead of mean) to push model past "pass 2/3" plateau
- Next validation at step 100

---

## wandb Runs (internal only — not accessible to external collaborators)

| Run ID | Experiment | Steps | Link |
|--------|-----------|-------|------|
| jt1o5lti | exp_080 | 51-60 (v3) | https://wandb.ai/patronusai/grpo-dialog/runs/jt1o5lti |
| 8w9535lz | exp_079 | 41-50 + val@50 | https://wandb.ai/patronusai/grpo-dialog/runs/8w9535lz |
| o4c5rhty | exp_078 | 36-44 | https://wandb.ai/patronusai/grpo-dialog/runs/o4c5rhty |
| kee1qy11 | exp_077 | 26-35 | https://wandb.ai/patronusai/grpo-dialog/runs/kee1qy11 |
| 47f3tgda | exp_076 | 21-27 + val@25 | https://wandb.ai/patronusai/grpo-dialog/runs/47f3tgda |
| elfw9azc | exp_075 | 11-20 | https://wandb.ai/patronusai/grpo-dialog/runs/elfw9azc |
| h4vmyss1 | exp_073 | segment 3 (prev session) | https://wandb.ai/patronusai/grpo-dialog/runs/h4vmyss1 |
| bfdhf5a9 | exp_072 | segment 2 (prev session) | https://wandb.ai/patronusai/grpo-dialog/runs/bfdhf5a9 |
| bothre6t | exp_071 | segment 1 (prev session) | https://wandb.ai/patronusai/grpo-dialog/runs/bothre6t |
| 31nxj1q2 | — | Best LoRA smoke test (0.84 mean) | https://wandb.ai/patronusai/grpo-dialog/runs/31nxj1q2 |

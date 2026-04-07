# First Successful GRPO Training Run

**Date**: 2026-04-07
**wandb**: https://wandb.ai/patronusai/grpo-dialog/runs/zv1jpta4

## Results

| Metric | Value |
|--------|-------|
| Total steps | 145 |
| Loss | 0.0000 |
| Avg Reward | 0.0000 |
| Mean Generation Length | 514.7 tokens |
| Training FLOPS | 616 TFLOPS |
| GPU Utilization (training) | 15.6% |
| Time per step | ~57s |

### Timing Breakdown (per step)

| Phase | Time | % |
|-------|------|---|
| Generation (rollouts) | 40.5s | 71% |
| Checkpointing | 7.2s | 13% |
| Policy training | 5.7s | 10% |
| Logprob inference | 1.3s | 2% |
| Other | 2.3s | 4% |

### Throughput

| Metric | Value |
|--------|-------|
| E2E Samples/sec | 0.28 |
| E2E Tokens/sec | 2,314 |
| Training Tokens/sec/gpu | 5,794 |
| Generation Tokens/sec/gpu | 1,629 |

## Configuration

**Config file**: `patronus/scripts/envs/dialog/configs/grpo_dialog.yaml`

### Model
- **Model**: Qwen/Qwen3-4B-Instruct-2507
- **Precision**: bfloat16
- **Max sequence length**: 16384

### GRPO Hyperparameters
- **num_prompts_per_step**: 4 (tasks per step)
- **num_generations_per_prompt**: 4 (rollouts per task)
- **train_global_batch_size**: 16 (4 x 4)
- **train_micro_batch_size**: 1
- **max_num_epochs**: 5
- **max_num_steps**: 10000
- **normalize_rewards**: true
- **use_leave_one_out_baseline**: true
- **seed**: 42

### Loss Function
- **ratio_clip_min/max**: 0.2 (PPO-style clipping)
- **reference_policy_kl_penalty**: 0 (no KL constraint)
- **token_level_loss**: true

### Optimizer
- **AdamW**
- **lr**: 5.0e-6 (constant, no scheduler)
- **weight_decay**: 0.1
- **betas**: [0.9, 0.98]
- **max_grad_norm**: 1.0

### Training Backend
- **DTensor v2** (Automodel/FSDP2)
- **activation_checkpointing**: true
- **cpu_offload**: false
- **tensor_parallel_size**: 1

### Generation (vLLM)
- **temperature**: 1.0
- **top_p**: 1.0
- **gpu_memory_utilization**: 0.9
- **colocated**: false (separate GPUs for vLLM and training)

### Dialog Environment
- **max_turns**: 25 (user-assistant exchanges)
- **stop_token**: ###STOP###
- **user_model**: gpt-4o via OpenAI API

## GPU Layout (6 GPUs total)

| GPUs | Role | Memory Used |
|------|------|-------------|
| 2-3 | vLLM generation (2 workers) | ~80 GB each |
| 4-7 | FSDP training (4 workers) | ~29 GB each |

## Data

| Split | File | Tasks |
|-------|------|-------|
| Train | `car_sales_train.jsonl` | 118 (31 easy + 87 medium) |
| Validation | `car_sales_hard.jsonl` | 76 |

### Token Distribution (training set)

| Range | Count | % |
|-------|-------|---|
| 4000-7000 | 52 | 44% |
| 7000-10000 | 29 | 25% |
| 10000-13000 | 37 | 31% |
| Min | 4,930 | |
| Median | 9,350 | |
| Max | 12,617 | |

## Checkpoints

Saved to `results/grpo-dialog/` with `keep_top_k: 3` and `save_period: 10`.

## Observations

1. **Reward stayed at 0.0** throughout training. The base Qwen3-4B model doesn't earn rewards on car sales dialog tasks out of the box. Needs more steps, hyperparameter tuning, or curriculum learning.
2. **Loss at 0.0** is expected when reward is 0.0 -- GRPO loss depends on advantage signals which are flat when all rollouts score the same.
3. **Generation dominates step time** (71%) since each rollout is a multi-turn dialog with tool calls, routed through NeMo-Gym to the dialog agent which calls both the policy model and the OpenAI user model.
4. **Some prompts exceeded 8192 tokens** at the earlier config -- bumping to 16384 fixed this and allowed all 118 tasks to be used.

## Run Command

```bash
WANDB_API_KEY=<key> \
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train.jsonl \
    cluster.gpus_per_node=6
```

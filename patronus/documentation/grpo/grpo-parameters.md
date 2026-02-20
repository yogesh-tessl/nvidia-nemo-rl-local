# GRPO Parameter Catalogue

> **Summary:** Complete GRPO parameter reference. Key parameters to change first: `grpo.num_prompts_per_step`, `grpo.num_generations_per_prompt`, `loss_fn.reference_policy_kl_penalty`, and `policy.generation.temperature`.

**Related documents:**
- [GRPO Data and Environments](grpo-data-and-environments.md) -- data formats and environment configuration
- [GRPO Examples](grpo-examples.md) -- practical examples
- [SFT Parameters](../sft/sft-parameters.md) -- shared parameters with different GRPO defaults

---

## 1. GRPO Algorithm (`grpo.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `num_prompts_per_step` | int | 32 | Unique prompts per step |
| `num_generations_per_prompt` | int | 16 | Responses per prompt (for advantage estimation) |
| `max_rollout_turns` | int | 1 | Max turns for multi-turn environments |
| `max_num_epochs` | int | 1 | Max epochs |
| `max_num_steps` | int | 1000000 | Max training steps |
| `normalize_rewards` | bool | true | Normalize rewards across batch |
| `use_leave_one_out_baseline` | bool | true | Exclude current sample from advantage baseline |
| `overlong_filtering` | bool | false | Mask sequences hitting max length without EOS |
| `val_period` | int | 10 | Validate every N steps |
| `seed` | int | 42 | Random seed |

Total rollouts per step = `num_prompts_per_step * num_generations_per_prompt` (default: 512).

---

## 2. Advantage Estimator (`grpo.adv_estimator.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `name` | str | `"grpo"` | `"grpo"` or `"reinforce_plus_plus"` |
| `normalize_rewards` | bool | true | Normalize within prompt group |
| `use_leave_one_out_baseline` | bool | false | Leave-one-out baseline |

---

## 3-4. Reward Shaping and Scaling (`grpo.reward_shaping.*`, `grpo.reward_scaling.*`)

**Shaping:** `enabled`, `overlong_buffer_length`, `overlong_buffer_penalty`, `stop_properly_penalty_coef`. Incompatible with async GRPO.

**Scaling:** Linear mapping from `[source_min, source_max]` to `[target_min, target_max]`. Incompatible with async GRPO.

---

## 5. Async GRPO (`grpo.async_grpo.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `enabled` | bool | false | Overlap generation with training |
| `max_trajectory_age_steps` | int | 1 | Max staleness for trajectories |
| `in_flight_weight_updates` | bool | false | Update weights during generation |

Requires `loss_fn.use_importance_sampling_correction=true`. Incompatible with `use_dynamic_sampling`, `reward_scaling`, `reward_shaping`.

---

## 6. Loss Function (`loss_fn.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `reference_policy_kl_penalty` | float | 0.01 | KL penalty (beta); higher = more conservative |
| `reference_policy_kl_type` | str | `"k3"` | KL approximation: `"k1"`, `"k2"`, `"k3"` |
| `ratio_clip_min` / `ratio_clip_max` | float | 0.2 / 0.2 | PPO clipping bounds |
| `ratio_clip_c` | float/null | null | Dual-clipping for negative advantages (~3) |
| `use_importance_sampling_correction` | bool | false | Required for async GRPO |
| `token_level_loss` | bool | true | Token-level loss computation |
| `force_on_policy_ratio` | bool | false | Force ratio=1.0 |

---

## 7-9. Generation and vLLM (`policy.generation.*`)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `backend` | str | `"vllm"` | `"vllm"` or `"sglang"` |
| `temperature` | float | 1.0 | Sampling temperature |
| `max_new_tokens` | int | max_seq_len | Max tokens per response |
| `colocated.enabled` | bool | true | Share training GPUs |
| `vllm_cfg.tensor_parallel_size` | int | 1 | vLLM TP |
| `vllm_cfg.gpu_memory_utilization` | float | 0.6 | GPU fraction for vLLM |
| `vllm_cfg.async_engine` | bool | false | Async engine (required for PP > 1) |

---

## 10. Environment (`env.*`)

Environment-specific config keyed by name:
```yaml
env:
  math:
    num_workers: 8
    math_verify_impl: "hf_math_verify"
```

See [GRPO Data and Environments](grpo-data-and-environments.md) for environment-specific parameters.

---

## 11. Scheduler

GRPO default: linear warmup (0.1x → 1.0x over 50 steps) then constant LR.

---

## 12. Shared Parameters: SFT vs GRPO Defaults

| Parameter | SFT | GRPO | Why |
|-----------|-----|------|-----|
| `optimizer.kwargs.weight_decay` | 0.1 | 0.01 | RL uses lower weight decay |
| `optimizer.kwargs.betas` | [0.9, 0.98] | [0.9, 0.999] | Standard Adam betas for GRPO |
| `optimizer.kwargs.eps` | 1e-5 | 1e-8 | Standard Adam epsilon |
| `sequence_packing.enabled` | false | true | Variable-length GRPO responses |
| `train_global_batch_size` | 32 | 512 | Needs prompts * generations |
| `checkpointing.metric_name` | `"val:val_loss"` | `"val:accuracy"` | Different targets |
| `checkpointing.higher_is_better` | false | true | Lower loss vs higher accuracy |

---

## GRPO Impact Matrix

| Parameter | Speed | Quality | Memory | Mechanism |
|-----------|:---:|:---:|:---:|-------|
| `num_prompts_per_step` ↑ | ++ | ++ | + | More diverse prompts |
| `num_generations_per_prompt` ↑ | ++ | ++ | ++ | Better advantage estimation |
| `reference_policy_kl_penalty` ↑ | -- | ++ | -- | More conservative updates |
| `ratio_clip_min/max` ↓ | -- | ++ | -- | Tighter clipping = more stable |
| `temperature` ↑ | -- | ++ | -- | More exploration |
| `async_grpo.enabled` | ++ | - | + | Overlaps gen with training |
| `gpu_memory_utilization` ↑ | + | -- | ++ | More KV cache for vLLM |
| `colocated.enabled=false` | - | -- | ++ | Allows parallel gen+train |

Legend: `++` = large positive, `+` = moderate positive, `--` = no impact, `-` = moderate negative

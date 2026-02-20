# GRPO Running Examples

> **Summary:** Practical GRPO examples including async mode, multi-turn rollouts, and key metrics to monitor. For parameter details see [GRPO Parameters](grpo-parameters.md).

**Related documents:**
- [GRPO Parameters](grpo-parameters.md) -- complete parameter reference
- [GRPO Data and Environments](grpo-data-and-environments.md) -- data formats and environments

---

## Basic GRPO Run

```bash
uv run examples/run_grpo.py --config examples/configs/grpo_math_1B.yaml
```

Trains `Qwen/Qwen2.5-1.5B` on `OpenMathInstruct-2`: 32 prompts * 16 generations = 512 rollouts per step. MathEnvironment verifies answers (1.0/0.0). Colocated vLLM generation, sequence packing, ClippedPGLoss with KL penalty (beta=0.01).

---

## GRPO Training Loop

Per training step:
1. Sample `num_prompts_per_step` (32) prompts
2. Generate `num_generations_per_prompt` (16) responses via vLLM → 512 total
3. Compute logprobs under current policy
4. Score with environment (e.g., MathEnv → 0.0 or 1.0)
5. Compute group-relative advantages (normalize within prompt group, optionally leave-one-out)
6. ClippedPGLoss (PPO-style ratio clipping + KL penalty against reference model)
7. Gradient update (micro-batch accumulation, clipping, AdamW step)

---

## Async GRPO

Overlaps generation with training for better GPU utilization:

```bash
uv run examples/run_grpo.py --config examples/configs/grpo_math_1B.yaml \
    grpo.async_grpo.enabled=true loss_fn.use_importance_sampling_correction=true
```

**Requires** `use_importance_sampling_correction=true`. **Incompatible** with `use_dynamic_sampling`, `reward_scaling`, `reward_shaping`. For maximum overlap, enable in-flight weight updates: `grpo.async_grpo.in_flight_weight_updates=true`.

---

## Multi-Turn Rollouts

```bash
uv run examples/run_grpo.py grpo.max_rollout_turns=3
```

Each turn: generate → environment step (observation + reward + done) → generate again if not done.

---

## Key Metrics to Watch

### Multiplicative Token Probability Error (`token_mult_prob_error`)

Expected <1-2%. Measures average multiplicative error between inference and training token probabilities. Steep upward trend → weight refitting problem. Spiky → inference framework bug.

### KL Divergence (`gen_kl_error`, `policy_kl_error`, `js_divergence_error`)

All expected <1e-3. Spikes above threshold warrant investigation.

### Sampling Importance Ratio

Expected ~1.0. Deviations indicate systematic bias between backends.

### Entropy (`approx_entropy`)

Watch for entropy collapse (rapid decrease → policy becoming too deterministic).

### Training Metrics

| Metric | Purpose |
|--------|---------|
| `accuracy` | Mean reward (0-1 for math) |
| `pass@samples_per_prompt` | Pass rate across all generations per prompt |
| `fraction_of_samples_properly_ended` | Fraction that produced EOS |
| `generation_lengths` | Watch for length hacking |

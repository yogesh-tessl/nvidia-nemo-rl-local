# GRPO (Group Relative Policy Optimization)

GRPO is a reinforcement learning algorithm that generates multiple responses per prompt, scores them with environment rewards, computes group-relative advantages, and updates the policy with a clipped policy gradient loss with KL penalty.

## Which doc should I read?

- **Getting started** → [GRPO Examples](grpo-examples.md) (commands, training loop, async mode, metrics)
- **What parameters exist** → [GRPO Parameters](grpo-parameters.md) (complete catalogue, impact matrix)
- **How data/environments work** → [GRPO Data and Environments](grpo-data-and-environments.md) (formats, Math/Code/VLM envs)
- **Building custom environments** → [Custom Environments](grpo-custom-environments.md) (Wordle example, EnvironmentInterface, registry)

## How GRPO Differs from SFT

| Aspect | SFT | GRPO |
|--------|-----|------|
| Training signal | Supervised (ground truth) | Reinforcement (reward from environment) |
| Generation | None | vLLM rollouts (multiple per prompt) |
| Loss | NLLLoss (next-token) | ClippedPGLossFn (clipped ratio + KL penalty) |
| Reference model | Not needed | Yes (for KL divergence penalty) |
| Data | messages (full conversations) | prompts only (+ ground truth for environment) |
| Environments | None | MathEnv, CodeEnv, VLMEnv, RewardModelEnv, NemoGym/Dialog |

## Quick Start

```bash
uv run examples/run_grpo.py --config examples/configs/grpo_math_1B.yaml
```

## Key Concepts

- **Rollouts**: `num_prompts_per_step` * `num_generations_per_prompt` responses per step (default: 32 * 16 = 512).
- **Advantage estimation**: Rewards normalized within each prompt group. Optional leave-one-out baseline.
- **ClippedPGLoss**: PPO-style clipped policy ratio with KL penalty against reference model.
- **Colocated generation**: Default. Set `policy.generation.colocated.enabled=false` for dedicated GPUs.

## Entry Points

| Script | Purpose |
|--------|---------|
| `examples/run_grpo.py` | Standard and async GRPO |
| `examples/run_vlm_grpo.py` | VLM GRPO (multimodal) |

## Key Files

| File | Role |
|------|------|
| `nemo_rl/algorithms/grpo.py` | GRPOConfig, setup(), grpo_train(), async_grpo_train() |
| `nemo_rl/algorithms/loss_functions.py` | ClippedPGLossFn |
| `nemo_rl/experience/rollouts.py` | Rollout generation and experience management |
| `nemo_rl/environments/` | Math, Code, VLM, RewardModel, NemoGym environments |
| `examples/configs/grpo_math_1B.yaml` | Base GRPO config |

## See Also

- [Framework Overview](../nemo/overview.md) -- how GRPO fits into NeMo RL
- [SFT Documentation](../sft/README.md) -- supervised fine-tuning alternative
- [VLM Differences](../vlm/vlm-differences.md) -- VLM-specific changes for GRPO
- [Dialog Walkthrough](../envs/grpo-dialog-walkthrough.md) -- dual-agent dialog environment via NeMo-Gym
- [Wordle Walkthrough](../envs/grpo-wordle-walkthrough.md) -- native game environment step-by-step
- [Codebase Exploration](../envs/grpo-codebase-exploration.md) -- Docker MCP environment (disabled on EKS)

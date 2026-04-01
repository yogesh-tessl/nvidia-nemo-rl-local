# Dialog Gym Adjustments

Patronus-specific fixes to the NeMo-Gym dialog agent for Kubeflow pipeline
compatibility.

## Sampling parameter propagation

**Problem**: The colocated vLLM server asserts that incoming HTTP requests match
the GRPO generation config's sampling parameters (`temperature`, `top_p`). NeMo
RL sets these in `responses_create_params` at the rollout level, but the
`patronus_dialog_agent` discarded them when constructing per-turn model calls.
This caused an `AssertionError` on every rollout.

**Root cause**: The `Agent` class in `agents.py` rebuilt fresh
`NeMoGymResponseCreateParamsNonStreaming` bodies with only `input` and `tools`
for each dialog turn, dropping all other fields. The upstream `simple_agent`
does not have this problem because it passes `responses_create_params` through
unchanged via `body.model_copy(update={"input": ...})`.

**Fix**: Generic `sampling_params` dict threaded through the dialog agent.

Files changed:

- `patronus/scripts/dependencies/responses_api_agents/patronus_dialog_agent/app.py`
  - Extracts non-structural fields from the incoming `responses_create_params`
    using `model_dump(exclude_unset=True)` minus `{input, tools, tool_choice,
    model, instructions}`.
  - Passes the resulting `sampling_params` dict to the assistant agent (not the
    user agent, which calls an external endpoint with its own defaults).
  - Includes `sampling_params` in the final `responses_create_params`
    reconstruction so NeMo RL sees them in the training output.

- `patronus/scripts/dependencies/responses_api_agents/patronus_dialog_agent/agents.py`
  - `Agent.__init__` accepts an optional `sampling_params: dict` argument.
  - `Agent.run` spreads `**self.sampling_params` into every
    `NeMoGymResponseCreateParamsNonStreaming` it constructs.

**How it works**: NeMo RL sets `temperature=1.0` and `top_p=1.0` in the
`responses_create_params` dict (see `nemo_rl/experience/rollouts.py:1127-1128`).
The dialog agent now extracts these and any other non-structural fields, then
includes them in every model call. The colocated vLLM sees matching values and
the assertion passes. If NeMo RL adds more sampling params in the future, they
propagate automatically.

## `checkpointing.save_optimizer` field

**Problem**: `CheckpointManager.__init__` expects a `save_optimizer` key in the
checkpointing config. Older config files (e.g., `grpo_dialog.yaml`) did not
include it, causing `KeyError: 'save_optimizer'`.

**Fix**: Added `save_optimizer: true` to all dialog GRPO config files:

- `examples/s3/configs/nvidia-nemo-rl/grpo_dialog.yaml`
- `examples/s3/configs/nvidia-nemo-rl/grpo_dialog_lora_1gpu.yaml`
- `examples/s3/configs/nvidia-nemo-rl/grpo_dialog_lora_multigpu.yaml`

## Qwen3-4B model update

Updated all three dialog GRPO config files for Qwen3-4B-Instruct-2507:

- `policy.model_name`: `Qwen/Qwen2.5-1.5B-Instruct` to
  `Qwen/Qwen3-4B-Instruct-2507`
- `policy.generation.vllm_cfg.http_server_serving_chat_kwargs`: added
  `reasoning_parser: qwen3` (matches KServe endpoint `--reasoning-parser=qwen3`)
- `env.nemo_gym.uses_reasoning_parser`: `false` to `true` (Qwen3 supports
  hybrid thinking)
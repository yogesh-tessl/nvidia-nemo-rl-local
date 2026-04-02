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
- `policy.generation.vllm_cfg.http_server_serving_chat_kwargs.tool_parser`:
  `hermes` (already present, matches KServe endpoint `--tool-call-parser=hermes`)

## Reasoning parser incompatibility with GRPO multi-turn dialog

**Problem**: Qwen3's reasoning parser (`reasoning_parser: qwen3`) generates
`<think>...</think>` tokens during generation. The reasoning parser strips these
from the response output, but vLLM still includes them in
`generation_token_ids`. On the next dialog turn, the `prompt_token_ids` are
computed from the stripped conversation history (without thinking tokens),
creating a gap. NeMo RL's contiguous token ID assertion
(`nemo_rl/environments/nemo_gym.py:195-201`) fails because the prompt no longer
matches the accumulated `seen_token_ids`.

**Root cause**: The reasoning parser strips `<think>` tokens from the response
text but they remain in `generation_token_ids`. The next turn's
`prompt_token_ids` (computed from the chat template applied to the stripped
history) doesn't include those tokens, so the prefix check
`seen_token_ids == prompt_token_ids[:len(seen_token_ids)]` fails.

**Fix**: Disabled reasoning parser for all dialog GRPO training configs:

- `reasoning_parser: qwen3` commented out in
  `http_server_serving_chat_kwargs`
- `env.nemo_gym.uses_reasoning_parser` set to `false`

This means Qwen3 runs in non-thinking mode during GRPO training. Tool calling
via `tool_parser: hermes` is unaffected and works correctly. The reasoning
parser can still be used for inference via KServe endpoints — the limitation
is only for GRPO training where token ID contiguity is required.

**Affected config files**:

- `examples/s3/configs/nvidia-nemo-rl/grpo_dialog.yaml`
- `examples/s3/configs/nvidia-nemo-rl/grpo_dialog_lora_1gpu.yaml`
- `examples/s3/configs/nvidia-nemo-rl/grpo_dialog_lora_multigpu.yaml`

## Non-colocated vLLM for multi-GPU LoRA training

**Problem**: In colocated mode, vLLM and training share the same GPUs via a
sleep/wake cycle. Even with sleep, the memory handoff causes OOM on sequences
longer than ~4k tokens — vLLM's cached state and training activations compete
for GPU memory.

**Root cause**: `colocated.enabled: true` means vLLM must release all GPU memory
before training starts (sleep level=1). With high `gpu_memory_utilization`, vLLM
reserves most of the GPU for KV cache, and the sleep/wake transition doesn't
always free enough for the training forward pass (especially with 16k+ context).

**Fix**: Switched `grpo_dialog_lora_multigpu.yaml` to non-colocated mode:

- `colocated.enabled: false` — vLLM runs on its own dedicated GPU permanently
- `colocated.resources.gpus_per_node: 1` — 1 GPU for vLLM inference
- `cluster.gpus_per_node: 3` — 3 GPUs for training (FSDP2 + LoRA + cpu_offload)
- `gpu_memory_utilization: 0.9` — vLLM can use most of its dedicated GPU
- `max_total_sequence_length: 16384` — 16k context now fits comfortably

**Layout on g6e-12xl (4x L40S, 192GB total)**:

| GPUs | Role | Memory | Notes |
|------|------|--------|-------|
| 3x L40S | Training (FSDP2) | 144GB | LoRA adapters + cpu_offload for base model |
| 1x L40S | vLLM inference | 48GB | Qwen3-4B at 0.9 util = ~43GB KV cache |

Non-colocated mode requires `vllm` backend (not megatron) and explicit
`colocated.resources` — Ray schedules training and inference workers onto
separate GPUs automatically.

## Run examples

Full run definitions with all three configurations are documented in
`rl-platform-kubeflow/docs/nemo-rl-dialog-grpo.md`. Summary:

| Variant | Instance | Config | Status |
|---------|----------|--------|--------|
| Full fine-tune | g6e-12xl | `grpo_dialog.yaml` | **OOM** (needs g6e-48xl) |
| LoRA 1-GPU | g6e-4xl | `grpo_dialog_lora_1gpu.yaml` | **Working** |
| LoRA multi-GPU | g6e-12xl | `grpo_dialog_lora_multigpu.yaml` | **Working** (recommended) |

LoRA multi-GPU is the recommended configuration: non-colocated mode with 3
training GPUs + 1 dedicated inference GPU eliminates memory contention and
supports 16k+ context windows.
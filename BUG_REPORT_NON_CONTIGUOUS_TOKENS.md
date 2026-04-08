# Bug Report: Non-contiguous token assertion failure with reasoning models in GRPO

## Summary

When running GRPO training with `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (a reasoning/hybrid model) on multi-turn dialog tasks via NeMo-Gym, training crashes intermittently with a non-contiguous token assertion error in `nemo_rl/environments/nemo_gym.py:196`. The crash occurs after 20+ successful training steps and appears to be triggered when long dialog conversations approach the `max_model_len` limit (16384 tokens).

## Environment

- **NeMo-RL**: v0.5.0rc0 (patronus-ai fork, branch `yoshinari/bare-metal-grpo-dialog`)
- **NeMo-Gym**: submodule at commit `23cdeb3`
- **vLLM**: 0.17.0
- **Model**: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (NemotronH architecture, reasoning model with `<think>` tokens)
- **Task**: Patronus Gym car sales dialog (multi-turn, tool calling)
- **Config**: `max_total_sequence_length: 16384`, `force_hf: true`, no tool_parser, no reasoning_parser
- **Hardware**: 6x H100 80GB (2 vLLM + 4 training, non-colocated)

## Error

```
File "/workspace/yoshinari/nvidia-nemo-rl/nemo_rl/environments/nemo_gym.py", line 196, in _postprocess_nemo_gym_to_nemo_rl_result
    seen_token_ids
AssertionError: Non-contiguous messages found! This may be a tokenization issue 
where certain tokens are combined when messages are concatenated, or it may be 
due to part of the chat history being truncated (like if super long history is 
truncated or if reasoning is stripped out).
```

## Root Cause Analysis

The assertion at `nemo_gym.py:196` checks that token IDs from sequential dialog turns are contiguous — i.e., each turn's `prompt_token_ids` should start with all previously seen token IDs as a prefix.

We decoded the tokens at the divergence point (position 16017 out of 16023 seen tokens):

```
Seen tokens:   ...<|im_end|>\n<|im_start|>assistant\n...
Output prompt: ...<|im_end|>\n<|im_start|>user\n...
```

**The seen tokens accumulated through the dialog expect the next message to be from `assistant`, but the output prompt starts with `user` at this position.** This indicates that vLLM truncated the conversation history to fit within `max_model_len=16384`, dropping earlier messages. When this happens:

1. The `seen_token_ids` list in `_postprocess_nemo_gym_to_nemo_rl_result` has accumulated all tokens from all previous turns
2. The next turn's `prompt_token_ids` was re-tokenized by vLLM with some earlier messages removed to fit the context window
3. The prefix no longer matches because the truncated prompt is shorter than the accumulated seen tokens

### Contributing factors

1. **Reasoning model overhead**: Nemotron Nano generates `<think>...</think>` blocks before each response. Without a reasoning parser (which we cannot use because it also breaks this same assertion by stripping tokens), these thinking tokens inflate the context significantly. Mean generation length was 2239 tokens vs 514 tokens for Qwen3-4B on the same tasks.

2. **Multi-turn dialog with tool calls**: Car sales dialog tasks involve 10-20+ turns of user↔assistant exchanges with interleaved tool calls. Combined with the system prompt (~4000-8000 tokens for tool schemas) and reasoning tokens, conversations frequently approach the 16384 token limit.

3. **Intermittent nature**: The crash only occurs when a specific dialog happens to exceed the context window. Training ran successfully for 20 steps before hitting a long-enough conversation. With Qwen3-4B (no reasoning tokens, shorter generations), we completed 145 steps without this issue.

## Relevant Code

`nemo_rl/environments/nemo_gym.py:177-224`:

```python
def _postprocess_nemo_gym_to_nemo_rl_result(self, nemo_gym_result, tokenizer):
    nemo_rl_message_log = []
    seen_token_ids: List[int] = []
    for output_item_dict in nemo_gym_result["response"]["output"]:
        if "generation_token_ids" not in output_item_dict:
            continue

        # THIS ASSERTION FAILS:
        assert (
            seen_token_ids
            == output_item_dict["prompt_token_ids"][: len(seen_token_ids)]
        ), "Non-contiguous messages found!..."

        # ... builds message log from token IDs ...
        seen_token_ids.extend(nemo_rl_message_log[-2]["token_ids"])
        seen_token_ids.extend(nemo_rl_message_log[-1]["token_ids"])
```

The assertion assumes `prompt_token_ids` for turn N always starts with the full concatenation of all tokens from turns 1..N-1. This breaks when vLLM truncates the context.

## Impact

- Training crashes and must be restarted
- All training steps since the last checkpoint are lost
- Affects any reasoning model (Nemotron Nano, DeepSeek-R1, etc.) on long multi-turn tasks
- Also affects non-reasoning models if dialogs are long enough to hit context limits

## Suggested Fixes

1. **Graceful handling of truncation**: Instead of asserting contiguity, detect truncation and adjust `seen_token_ids` to match the truncated prompt prefix. The token IDs can still be correctly split — just align from the end of the prompt rather than the beginning.

2. **Skip the sample**: If non-contiguous tokens are detected, skip that specific rollout sample (set `loss_multiplier=0`) rather than crashing the entire training step.

3. **Prevent truncation**: Cap the dialog's max_turns based on estimated token budget, or filter out tasks whose prompts are already close to the context limit.

## Reproduction

```bash
# Using patronus-ai/nvidia-nemo-rl branch yoshinari/bare-metal-grpo-dialog

CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
HF_HUB_OFFLINE=1 \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_all.jsonl \
    cluster.gpus_per_node=6

# With policy.model_name=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
# Crashes within ~20-30 steps
```

## wandb Run

https://wandb.ai/patronusai/grpo-dialog/runs/1ei9md8i

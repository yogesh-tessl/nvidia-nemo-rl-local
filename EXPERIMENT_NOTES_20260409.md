# Experiment Notes — Insurance Summary

Last updated: 2026-04-09

## Working Directory
`/workspace/yoshinari/nvidia-nemo-rl` on branch `yoshinari/grpo-dialog-v2-tool-parsing`

## What Works (Proven in Smoke Tests)

**10-step smoke test succeeded twice** with tool calls executing, non-zero rewards, no OOM:

1. **Tool parser only** (wandb: `n2js616q`): mean reward 0.590, 646 tool calls, action_call mean 0.496
2. **Tool parser + reasoning parser** (wandb: `5z85pqzz`): mean reward 0.641, 1244 tool calls, action_call mean 0.491

Saved configs at:
- `patronus/scripts/envs/dialog/configs/grpo_dialog_working_no_reasoning_parser.yaml`
- `patronus/scripts/envs/dialog/configs/grpo_dialog_working_with_reasoning_parser_smoke.yaml`

## Critical Changes That Unlocked Training

1. **Tool parser `qwen3_coder`** — Without it, 0 tool calls executed across 2976 samples. Model generated `<tool_call>` XML as text but vLLM never parsed them into structured function_call objects. The dialog agent only looks for `NeMoGymResponseFunctionToolCall` items.

2. **Mean reward instead of AND-gate** — Binary AND gave 0.0 for all samples (zero gradient). Changed `app.py` line ~391: `aggregate_reward = sum(scores) / len(scores)` instead of `1.0 if all pass else 0.0`.

3. **Non-monotonic trajectory assertion → warn+skip** — `vllm_worker_async.py` line ~111. Tool parser restructures tokens, breaking monotonicity. Returns original tokens instead of crashing.

4. **Non-contiguous token assertion → warn+skip** — `nemo_gym.py` line ~196. Context truncation or reasoning parser causes gaps. Returns minimal result with `skip_sample=True`, `loss_multiplier=0`.

5. **Async GRPO + importance sampling** — `use_importance_sampling_correction: true` required for async.

## Current Config (Full Training Run)
`patronus/scripts/envs/dialog/configs/grpo_dialog.yaml`

Key settings: Nemotron-3-Nano-4B-BF16, async GRPO (age=2), qwen3_coder + nano_v3 parsers, mean reward, group 8, batch 32, LR 2.81e-6, max_turns 12, user temp 0, 16384 seq len, 7 epochs, `force_hf: true`.

## Data
- Train: `car_sales_train_v2.jsonl` (70 tasks: all easy + 45% medium)
- Val: `car_sales_test_v2.jsonl` (124 tasks: 55% medium + all hard)
- All JSONL files need `agent_ref` field (added by setup script)

## Known Issues

1. **16385 token overflow** — Some dialogs grow to exactly 16385 tokens (1 over limit). Causes generation stall in async mode (retries forever). Fix: bump `max_total_sequence_length` to 16512 or 17408. Risk: OOM if too high (training GPUs used 68GB at 16384).

2. **Reasoning parser skip rate** — nano_v3 strips `<think>` tokens causing non-contiguous samples. Skipped via `loss_multiplier=0`. Monitor skip rate.

3. **`force_hf: true` required** — Automodel's custom NemotronH class uses `model.model.layers`, parallelizer expects `model.backbone.layers`. HF remote code version has `.backbone`.

## Environment Setup
- venv: `/workspace/yoshinari/nvidia-nemo-rl/.venv`
- CUDA 12.8 host → needs `LD_LIBRARY_PATH` for nvjitlink, `NEMO_RL_PY_EXECUTABLES_SYSTEM=1`
- `mamba-ssm`, `causal-conv1d` installed for NemotronH
- HF models cached at `/workspace/.cache/huggingface`
- Need `HF_HUB_OFFLINE=1` due to intermittent HF API timeouts

## Run Command
```bash
HF_HUB_OFFLINE=1 HF_HOME=/workspace/.cache/huggingface HF_TOKEN=<token> \
WANDB_API_KEY=<key> CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_train_v2.jsonl \
    cluster.gpus_per_node=6
```

## Git Branches
- `yoshinari/bare-metal-grpo-dialog` — original bare-metal setup, Qwen3 run
- `yoshinari/grpo-dialog-v2-tool-parsing` — current, with tool parser + mean reward + async
- `feat/agent-completion-params` on `patronus-nemo-gym-integrations` — user temperature knob

## Archived Results
- `results/grpo-dialog-nemotron4b-20260407/` — first Nemotron run (no tool parser, 0 reward)
- `results/grpo-dialog-nemotron4b-notemperature-20260408/` — 170 steps, 0 reward
- `results/grpo-dialog-v2-toolparser-no-reasoning-10steps/` — smoke test 1
- `results/grpo-dialog-v2-reasoning-parser-smoke-10steps/` — smoke test 2

## What To Try Next
- Bump `max_total_sequence_length` to 16512 or 17408 to avoid 16385 stall
- Or use 3 vLLM + 5 training GPUs for more memory headroom
- Context parallelism (CP) for long sequences (untested, may open new issues)
- KL penalty 0.003-0.01 if reward hacking observed
- Filter training tasks whose prompts are close to token limit

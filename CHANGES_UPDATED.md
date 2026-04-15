# Changes to NeMo-RL for GRPO Dialog Training

Patches and extensions made to NeMo-RL for multi-turn tool-calling dialog training with Nemotron models on bare-metal CUDA 12.8.

## NeMo-RL Code Changes

### Chunked log_softmax
[`nemo_rl/distributed/model_utils.py#L34-L1419`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/nemo_rl/distributed/model_utils.py#L34)

Full `log_softmax` on `(seq_len, vocab_size)` tensors OOMs for large vocabularies (e.g., `(8192, 151936)` = ~4.6GB). We chunk 512 positions at a time.

### Async trajectory collector epoch wrapping
[`nemo_rl/algorithms/async_utils.py#L404`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/nemo_rl/algorithms/async_utils.py#L404)

`AsyncTrajectoryCollector._collection_loop` iterated the dataloader once (single epoch) and silently stopped. The synchronous GRPO path wraps this in `while current_epoch < max_num_epochs`, but the async path didn't. With small datasets the collector exhausts within one epoch and training stalls forever. Fixed by wrapping in `while self.running and epoch < max_num_epochs`.

### Non-contiguous token assertion → warn+skip
[`nemo_rl/environments/nemo_gym.py#L201`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/nemo_rl/environments/nemo_gym.py#L201)

The reasoning parser strips `<think>` tokens, making the token sequence non-contiguous. Converted the assertion to a warning and set `loss_multiplier=0` to skip affected samples.

### Non-monotonic trajectory → warn+skip
[`nemo_rl/models/generation/vllm/vllm_worker_async.py#L115`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/nemo_rl/models/generation/vllm/vllm_worker_async.py#L115)

The tool parser restructures token IDs, breaking monotonicity assumptions. Same warn+skip approach.

### Loss multiplier for skipped samples
[`nemo_rl/experience/rollouts.py#L1271`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/nemo_rl/experience/rollouts.py#L1271)

`loss_multiplier=0` for samples skipped due to non-contiguous tokens or non-monotonic trajectories.

### Reasoning parser plugin loading
[`nemo_rl/models/generation/vllm/vllm_worker_async.py#L334-L337`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/nemo_rl/models/generation/vllm/vllm_worker_async.py#L334)

Added loading of `reasoning_parser_plugin` for custom reasoning parsers (e.g., `nano_v3` for NemotronH).

### Meta tensor guard
[`3rdparty/Automodel-workspace/Automodel/nemo_automodel/components/utils/model_utils.py#L116`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/3rdparty/Automodel-workspace/Automodel/nemo_automodel/components/utils/model_utils.py#L116)

`.item()` fails on meta tensors during CUDA 12.8 initialization. Added `.is_meta` check.

### Ray actor environment registry
[`nemo_rl/distributed/ray_actor_environment_registry.py#L19-L38`](https://github.com/patronus-ai/nvidia-nemo-rl-local/blob/yoshinari/grpo-dialog-v3-lora-refit-fix/nemo_rl/distributed/ray_actor_environment_registry.py#L19)

Extended `NEMO_RL_PY_EXECUTABLES_SYSTEM` to cover DTensor, Automodel, and NemoGym workers (originally only covered vLLM/SGLang/MCore).

## Environment / Dependencies

| Change | Why |
|--------|-----|
| `uv sync --extra vllm` | Install vLLM in the main venv |
| `uv pip install -e 3rdparty/Automodel-workspace/Automodel` | `nemo_automodel` needed by DTensor workers |
| `uv pip install -e 3rdparty/Gym-workspace/Gym` | `nemo_gym` needed by NemoGym Ray actor |
| Commented out `deep_ep` in `pyproject.toml` | Can't compile against mismatched CUDA 12.8/12.9 toolkit |

## CUDA 12.8 Workarounds

| Change | Why |
|--------|-----|
| `LD_LIBRARY_PATH=.venv/.../nvidia/nvjitlink/lib:$LD_LIBRARY_PATH` | Force pip-bundled 12.9 nvJitLink over system 12.8 |
| `NEMO_RL_PY_EXECUTABLES_SYSTEM=1` | Skip per-worker venv builds that trigger CUDA compilation |
| Meta tensor `.item()` guard in Automodel | torch 2.10 + torchao version mismatch |

## Config: GRPO Training (`patronus/scripts/envs/dialog/configs/grpo_dialog.yaml`)

Current production config for Nemotron-3-Nano-4B-BF16 with LoRA:

| Setting | Value | Why |
|---------|-------|-----|
| Model | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | |
| LoRA | rank 16, alpha 32, `match_all_linear: true`, `use_triton: false` | Triton kernel fails on CUDA 12.8 |
| `force_hf: true` | Custom Automodel class lacks `.backbone` needed by parallelizer |
| Async GRPO | `trajectory_age=3`, `importance_sampling=true` | Age reduced from 4 for fresher trajectories |
| Batch | 3 prompts × 8 generations = 24 rollouts/step | |
| Seq length | 24,576 | Dialogs with reasoning + tool XML grow past 16K |
| Tool parser | `qwen3_coder` | Required for NemotronH tool call execution |
| Reasoning parser | `nano_v3` (via plugin) | Strips `<think>` blocks |
| GPUs | 2 vLLM (gpu_mem_util=0.85) + 6 training (FSDP) | |
| Checkpointing | `save_period=5`, `save_optimizer=false` | LoRA optimizer state causes DCP key mismatch on resume |

## Config: Dialog Environment (`patronus_dialog.yaml` in Gym overlay)

| Setting | Value | Why |
|---------|-------|-----|
| `max_turns: 12` | Balance between tool usage and truncation |
| `stop_token: "###STOP###"` | Dialog termination signal |
| `user_completion_params.temperature: 0` | Deterministic user simulator for lower GRPO group variance |
| User model | gpt-4o via OpenAI API | |

## Reward Function (`3rdparty/Gym-workspace/Gym/.../app.py`)

Mean of 3 individual checks (partial credit): `mean(stop_signal, action_call, db_check)`. Changed from binary AND which gave zero gradient across 2384 consecutive samples.

Per-check scores logged via `REWARD_LOG` print statements for post-hoc analysis across reward function experiments.

## Data

| File | Contents |
|------|----------|
| `car_sales_train_v2.jsonl` | 70 tasks (31 easy + 39 medium) |
| `car_sales_train_v3.jsonl` | 95 tasks (+25 hard) |
| `car_sales_hotel_train_v4.jsonl` | 130 tasks (+35 hotel concierge) |
| `car_sales_val_small.jsonl` | 24 val tasks (8 medium + 16 hard) |
| `car_sales_test_v2.jsonl` | 124 test tasks (48 medium + 76 hard) |
| `sft_perfect_rollouts.jsonl` | 553 perfect rollouts for SFT warmup |

## SFT Warmup Pipeline

Config at `patronus/scripts/envs/dialog/configs/sft_warmup.yaml`. Extracts perfect rollouts (reward=1.0) from RL training, decodes token_ids to OpenAI messages format, runs SFT with same LoRA config, bridges checkpoint format from SFT to GRPO for RL resume.

## Operational Tools

| Tool | Purpose |
|------|---------|
| `auto_restart_training_template.sh` | Automated crash-restart loop for vLLM refit crashes |
| `compute_val_mean_reward.sh` | Post-hoc mean-only reward from REWARD_LOG in Ray logs |
| `RAY_TMPDIR=/workspace/.../tmp/ray` | Redirect Ray temp to larger volume |
| `RAY_ROTATION_MAX_BYTES=754974720` | Cap Ray log files at 720MB |

## Known Issues

1. **vLLM weight refit crash**: Engine dies after ~7-10 async weight refits (full 4B state dict transferred for LoRA — only 33M params modified). Workaround: crash-restart with `save_period=5`.
2. **LoRA-only partial refit**: Attempted to transfer only LoRA params — prevented crashes but broke tool calling (vLLM `load_weights` expects full state dict).
3. **FP8 KV cache**: NeMo-RL assertion blocks it for DTensor and async rollouts (vLLM itself supports it).
4. **NemotronH limitations**: No SDPA (blocks context parallelism), NCCL issues with TP=2 in Ray, no FP8 KV.

## GPU Layout (8x H100 80GB)

- GPUs 0-1: vLLM generation (2 workers, TP=1 each, 0.85 memory utilization)
- GPUs 2-7: FSDP training (6 workers, activation checkpointing, LoRA rank 16)

## Run Command

```bash
HF_HUB_OFFLINE=1 HF_HOME=/workspace/.cache/huggingface \
HF_TOKEN=<token> WANDB_API_KEY=<key> \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NEMO_RL_PY_EXECUTABLES_SYSTEM=1 \
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
RAY_TMPDIR=/workspace/tmp/ray \
RAY_ROTATION_MAX_BYTES=754974720 RAY_ROTATION_BACKUP_COUNT=3 \
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=<path_to_train.jsonl> \
    cluster.gpus_per_node=8 grpo.max_num_steps=150 grpo.max_num_epochs=7
```

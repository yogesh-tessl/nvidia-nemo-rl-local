# Onboarding Guide: NVIDIA Dialog GRPO/SFT Project

> For Varun and Yoshi — everything you need to get started on a new cluster.

---

## Quick Links

### Git Repositories

| Repo | Branch | What's in it |
|------|--------|-------------|
| [patronus-ai/nvidia-nemo-rl-local](https://github.com/patronus-ai/nvidia-nemo-rl-local) | `yoshinari/grpo-dialog-v3-lora-refit-fix` | Main training repo — SFT configs, data, scripts, GRPO configs, GPU debugging guide |
| [patronus-ai/patronus-nemo-gym-integrations](https://github.com/patronus-ai/patronus-nemo-gym-integrations) | `feat/per-task-tool-subset` | NeMo-Gym overlay — dialog environments, tool subsetting, completion params, all 5 domains (1000 tasks) |
| [patronus-ai/patronus-nemo-gym-integrations](https://github.com/patronus-ai/patronus-nemo-gym-integrations) | `feat/agent-completion-params` | Same as above minus tool subsetting |

### HuggingFace Datasets (PatronusAI org, all private)

| Dataset | Contents |
|---------|----------|
| [nvidia-dialog-cluster-archive](https://huggingface.co/datasets/PatronusAI/nvidia-dialog-cluster-archive) | Full cluster archive: eval results (43 files), task data, scripts, docs, messages |
| [gpt41-dialog-traces-152x10](https://huggingface.co/datasets/PatronusAI/gpt41-dialog-traces-152x10) | 1,444 raw gpt-4.1 teacher rollouts from 152 tasks x 10 attempts |
| [gpt41-dialog-sft-perfects-baked](https://huggingface.co/datasets/PatronusAI/gpt41-dialog-sft-perfects-baked) | 332 perfect traces with tool definitions baked into system message |

### HuggingFace Models (PatronusAI org, all private)

| Model | What |
|-------|------|
| [qwen3-4b-sft-gpt41-332perfects-step50](https://huggingface.co/PatronusAI/qwen3-4b-sft-gpt41-332perfects-step50) | Qwen3-4B LoRA adapter (also step75, step100) |
| [qwen3-30b-a3b-sft-gpt41-332perfects-step50](https://huggingface.co/PatronusAI/qwen3-30b-a3b-sft-gpt41-332perfects-step50) | Qwen3-30B-A3B LoRA adapter (also step75, step100) |
| [qwen3-4b-sft-gpt4o-dialog-step50](https://huggingface.co/PatronusAI/qwen3-4b-sft-gpt4o-dialog-step50) | Earlier 4B adapter from gpt-4o traces (also step25) |
| [talkie-1930-13b-base](https://huggingface.co/PatronusAI/talkie-1930-13b-base) | Mirrored for preservation (also talkie-1930-13b-it, talkie-web-13b-base) |

---

## Key Documents in This Repo

| Document | Purpose |
|----------|---------|
| [docs/gpu-process-debugging-guide.md](docs/gpu-process-debugging-guide.md) | Comprehensive guide to GPU process management, zombie kills, failure modes, version info |
| [ONBOARDING.md](ONBOARDING.md) | This file — links and getting started |
| [patronus/scripts/envs/dialog/configs/](patronus/scripts/envs/dialog/configs/) | All SFT and GRPO YAML configs |
| [patronus/scripts/envs/dialog/data/](patronus/scripts/envs/dialog/data/) | Training data (baked traces, filtered, thinking-augmented) |
| [patronus/scripts/envs/dialog/build_sft_data_with_tools.py](patronus/scripts/envs/dialog/build_sft_data_with_tools.py) | Convert teacher traces to SFT format with tool calls |
| [patronus/scripts/envs/dialog/bake_tools_into_system.py](patronus/scripts/envs/dialog/bake_tools_into_system.py) | Pre-render tool definitions to avoid HF datasets corruption |
| [patronus/scripts/envs/dialog/graft_thoughts.py](patronus/scripts/envs/dialog/graft_thoughts.py) | Post-hoc thinking injection using gpt-4.1 |

---

## Best Results

All with corrected eval settings: 65K context, 4096 max_output_tokens, temp=0.25, replace_developer_role_with_system: true.

```
Model                              Reward   Action Check   DB Check
30B Instruct baseline (zero-shot)   0.595    0.786 (6/28)   0.036 (1/28)
30B SFT best (LR=1.3e-5, filt)     0.624    0.835 (11/28)  0.036 (1/28)
30B Thinking baseline               0.576    0.694 (1/28)   0.036 (1/28)
4B Instruct baseline                0.467    0.544 (1/28)   0.036 (1/28)
4B SFT best                         0.484    0.634 (2/28)   0.036 (1/28)
```

DB check is immovable through SFT/prompting — needs RL.

---

## Critical Bugs (Must Fix on Any New Cluster)

1. **Developer role dropped by Qwen3**: Set `replace_developer_role_with_system: true` in vllm_model config
2. **HF datasets corrupts tool schemas**: Use `bake_tools_into_system.py` before saving JSONL
3. **max_output_tokens eats context**: Use 4096 (not 16384) + `--max-model-len 65536`
4. **nvjitlink symbol mismatch**: `LD_LIBRARY_PATH=.venv/lib/.../nvidia/nvjitlink/lib:$LD_LIBRARY_PATH`
5. **NeMo-Gym Ray/UV conflict**: `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`

---

## New Cluster Setup Checklist

1. Install uv, Node.js, git-lfs, Claude Code
2. Clone repos + checkout branches
3. `uv sync --extra automodel`
4. Apply NeMo-Gym overlay (cp from integrations to Gym-workspace)
5. Download models (Qwen3-4B, Qwen3-30B-A3B, optionally Thinking)
6. Set env vars (see gpu-process-debugging-guide.md Section 0 and 4)
7. Set API keys (HF, WandB, OpenAI, Baseten, GitHub)
8. Test: `curl localhost:8000/v1/models` after starting vLLM
9. Test: `ng_run` with NeMo-Gym
10. Quick SFT smoke test (2 steps)

---

## What to Try Next

1. **RL (GRPO) with all fixes** — developer role + context fixes → should improve db_check
2. **LoRA rank 64** — config ready: `sft_qwen3_30b_filtered_hrlr_r64.yaml`
3. **Expert LoRA via `force_hf: false`** — unlock MoE expert fine-tuning
4. **gpt-oss-120B traces** — Baseten endpoint ready, tool calling confirmed
5. **Tool subsetting** — `feat/per-task-tool-subset` branch ready
6. **More training data** — 506 traces with reward >= 0.9 available (using 295 currently)

---

## Team

- **Varun** — ML engineer, primary experimenter
- **Yoshi / Bartek** — Internal team
- **Rebecca** — CTO
- **Traian, Makesh** — NVIDIA technical contacts
- **Jedrzej** — Tool subsetting on Gym side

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

### Claude Code Conversation Transcript

The full Claude Code session transcript from the Node-5 India cluster (sanitized) is archived at:
- [`nvidia-dialog-cluster-archive/conversation/node5indiacluster_training_conversation.txt`](https://huggingface.co/datasets/PatronusAI/nvidia-dialog-cluster-archive/blob/main/conversation/node5indiacluster_training_conversation.txt)

This covers the entire multi-day session: SFT pipeline development, bug discovery and fixes, teacher trace collection, model evaluation, thinking model experiments, tool subsetting implementation, and cluster shutdown procedures.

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

## Step-by-Step: New Cluster From Scratch

### Step 1: Clone this repo
```bash
git clone https://github.com/patronus-ai/nvidia-nemo-rl-local.git nvidia-nemo-rl
cd nvidia-nemo-rl
git checkout yoshinari/grpo-dialog-v3-lora-refit-fix
```

### Step 2: Install system tools
```bash
# uv (Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc  # or restart shell

# Node.js (needed for Claude Code)
curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
apt-get install -y nodejs

# Claude Code
npm install -g @anthropic-ai/claude-code

# git-lfs
apt-get install -y git-lfs
git lfs install
```

### Step 3: Python environment
```bash
cd nvidia-nemo-rl
uv sync --extra automodel
# Creates .venv/ with torch, vllm, ray, transformers, nemo-rl, etc.
```

### Step 4: Set secrets
Get the actual values from your local copy of the unsanitized CLUSTER_REVIVAL_GUIDE.md.
```bash
export HF_TOKEN=<your_hf_token>
export WANDB_API_KEY=<your_wandb_key>
export OPENAI_API_KEY=<your_openai_key>
export BASETEN_API_KEY=<your_baseten_key>
```

### Step 5: Clone and apply NeMo-Gym overlay
```bash
cd ..  # parent of nvidia-nemo-rl
git clone https://github.com/patronus-ai/patronus-nemo-gym-integrations.git
cd patronus-nemo-gym-integrations
git checkout feat/per-task-tool-subset
git lfs pull  # Pull actual task data files (1000 tasks across 5 domains)

# Copy overlay into Gym workspace
NEMO_GYM=../nvidia-nemo-rl/3rdparty/Gym-workspace/Gym
cp -r nemo_gym_overlay/resources_servers/patronus_dialog $NEMO_GYM/resources_servers/
cp -r nemo_gym_overlay/responses_api_agents/patronus_dialog_agent $NEMO_GYM/responses_api_agents/
cd ../nvidia-nemo-rl
```

### Step 6: Download models
```bash
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
HF_HOME=/workspace/.cache/huggingface \
uv run python -c "
from huggingface_hub import snapshot_download
for model in ['Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-30B-A3B-Instruct-2507']:
    print(f'Downloading {model}...')
    snapshot_download(model)
    print('Done')
"
```

### Step 7: Smoke test vLLM
```bash
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
CUDA_VISIBLE_DEVICES=0 uv run python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-4B-Instruct-2507 --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes

# In another terminal:
curl -s http://localhost:8000/v1/models
# Should list the model
```

### Step 8: Smoke test NeMo-Gym
```bash
# Set up env.yaml in 3rdparty/Gym-workspace/Gym/:
cat > 3rdparty/Gym-workspace/Gym/env.yaml << 'EOF'
policy_base_url: http://localhost:8000/v1
policy_api_key: dummy
policy_model_name: Qwen/Qwen3-4B-Instruct-2507
user_base_url: https://api.openai.com/v1
user_api_key: <YOUR_OPENAI_KEY>
user_model_name: gpt-4o
EOF

# Set up vllm_model config with the developer role fix:
cat > 3rdparty/Gym-workspace/Gym/responses_api_models/vllm_model/configs/local_qwen3_policy.yaml << 'EOF'
policy_model:
  responses_api_models:
    vllm_model:
      entrypoint: app.py
      base_url: http://localhost:8000/v1
      api_key: dummy
      model: Qwen/Qwen3-4B-Instruct-2507
      return_token_id_information: false
      uses_reasoning_parser: false
      replace_developer_role_with_system: true
EOF

# Start NeMo-Gym:
cd 3rdparty/Gym-workspace/Gym
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 \
LD_LIBRARY_PATH=../../.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
../../.venv/bin/ng_run \
  "+config_paths=[responses_api_models/vllm_model/configs/local_qwen3_policy.yaml,resources_servers/patronus_dialog/configs/patronus_dialog.yaml]"
# Should see: "All 4 / 4 servers ready!"
```

### Step 9: Set up Claude Code
```bash
cd nvidia-nemo-rl
claude
# Claude will read CLAUDE.md and ONBOARDING.md automatically.
# For full memory from previous sessions, download from HF archive:
# huggingface-cli download PatronusAI/nvidia-dialog-cluster-archive cluster/cluster_claude_setup.txt
# Then copy memory files to ~/.claude/projects/<project-hash>/memory/
```

### Step 10: Download previous eval results (optional)
```bash
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH} \
uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download('PatronusAI/nvidia-dialog-cluster-archive', repo_type='dataset',
                 local_dir='/workspace/yoshinari/cluster-archive')
"
```

---

## Team

- **Varun** — ML engineer, primary experimenter
- **Yoshi / Bartek** — Internal team
- **Rebecca** — CTO
- **Traian, Makesh** — NVIDIA technical contacts
- **Jedrzej** — Tool subsetting on Gym side

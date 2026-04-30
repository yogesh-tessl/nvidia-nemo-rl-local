# GPU Process Management & Debugging Guide

## A Comprehensive Guide to Finding, Understanding, and Killing Processes in Multi-Framework GPU Training Environments

This document captures hard-won operational knowledge from running NeMo-RL, vLLM, NeMo-Gym (Ray-based), and PyTorch distributed training across multi-GPU H100 clusters. The failure modes, debugging strategies, and process lifecycle patterns described here apply broadly to any setup combining model training, inference serving, and orchestration frameworks.

---

## 0. Environment & Version Information

### 0.1 Hardware

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA H100 80GB HBM3 (8 per node) |
| GPU Driver | 580.126.09 |
| GPU Memory | 81559 MiB per GPU |
| Node configuration | Single-node (8 GPU) and dual-node (16 GPU) tested |

### 0.2 Software Stack

| Package | Version | Notes |
|---------|---------|-------|
| OS | Ubuntu 24.04.3 LTS | Kernel 6.8.0-106-generic |
| Python | 3.12.3 | Managed via `uv` (not conda/pip) |
| PyTorch | 2.10.0+cu129 | CUDA 12.9 runtime |
| CUDA Toolkit | 12.8 (build) / 12.9 (PyTorch) | Version mismatch requires `LD_LIBRARY_PATH` fix for nvjitlink |
| vLLM | 0.17.0 | Inference server for model serving + LoRA |
| Ray | 2.54.0 | Distributed orchestration for NeMo-RL and NeMo-Gym |
| Transformers | 5.3.0 | HuggingFace model loading |
| NeMo-RL | Custom fork (`patronus-ai/nvidia-nemo-rl-local`) | Branch: `yoshinari/grpo-dialog-v3-lora-refit-fix` |
| NeMo-Gym | Custom overlay (`patronus-ai/patronus-nemo-gym-integrations`) | Branch: `feat/per-task-tool-subset` |
| gym_dialog_core | 0.1.0 (wheel) | Dialog environment definitions |
| patronus_gym_rewards | 0.2.3 (wheel) | Reward function implementations |

### 0.3 Package Manager

The entire stack uses `uv` (not pip/conda). All commands are prefixed with `uv run` to execute within the managed virtual environment at `.venv/`. This means:
- `uv run python script.py` — runs script in the project venv
- `.venv/bin/python3` — the actual Python interpreter
- `.venv/bin/ng_run`, `.venv/bin/ng_collect_rollouts` — NeMo-Gym CLI tools installed as entry points

### 0.4 Critical Library Path Fix

CUDA 12.8 build tools vs CUDA 12.9 PyTorch runtime creates a symbol mismatch (`__nvJitLinkGetErrorLogSize_12_9`). Every GPU-using command must include:

```bash
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH}
```

Without this, `import torch` fails immediately. This is the single most common "nothing works" issue.

### 0.5 Models Tested

| Model | Type | Size | Params (Active) | GPUs Needed |
|-------|------|------|-----------------|-------------|
| Qwen3-4B-Instruct-2507 | Dense | ~8GB | 4B | 1 GPU |
| Qwen3-30B-A3B-Instruct-2507 | MoE | ~58GB | 3B active / 30B total | 2 GPUs (TP=2) for serving, 8 GPUs (EP=8) for training |
| Qwen3-30B-A3B-Thinking-2507 | MoE + Reasoning | ~58GB | 3B active / 30B total | 2 GPUs (TP=2), needs `--reasoning-parser deepseek_r1` |

### 0.6 Repository Structure

```
/workspace/yoshinari/nvidia-nemo-rl/           # Main training repo
├── .venv/                                      # uv-managed Python venv
├── examples/run_sft.py                         # SFT training entry point
├── examples/run_grpo.py                        # GRPO RL training entry point
├── nemo_rl/                                    # Core NeMo-RL library
├── patronus/scripts/envs/dialog/               # Dialog-specific configs, data, scripts
│   ├── configs/                                # YAML configs for SFT, GRPO, trajectory collection
│   └── data/                                   # Training data (JSONL)
├── 3rdparty/
│   ├── Gym-workspace/Gym/                      # NeMo-Gym checkout with overlay applied
│   │   ├── responses_api_models/vllm_model/    # vLLM model server (Responses→Chat conversion)
│   │   ├── responses_api_agents/patronus_dialog_agent/  # Dialog agent
│   │   ├── resources_servers/patronus_dialog/  # Environment + reward server
│   │   └── results/patronus_dialog/            # Eval result JSONLs
│   ├── Automodel-workspace/Automodel/          # NeMo Automodel (DTensor, MoE support)
│   └── Megatron-LM-workspace/Megatron-LM/     # Megatron-LM (optional backend)
└── results/                                    # Training checkpoints

/workspace/yoshinari/patronus-nemo-gym-integrations/  # Gym overlay source
└── nemo_gym_overlay/
    ├── resources_servers/patronus_dialog/       # Copied into Gym-workspace
    └── responses_api_agents/patronus_dialog_agent/
```

---

## 1. The System Architecture & Process Landscape

### 1.1 What's Running at Any Given Time

A typical training + evaluation cycle involves multiple independent process trees:

```
Training (NeMo-RL SFT/GRPO):
  └── uv run python examples/run_sft.py
      └── Ray head node (raylet)
          ├── DTensorPolicyWorkerV2 (rank 0) — GPU 0
          ├── DTensorPolicyWorkerV2 (rank 1) — GPU 1
          ├── ... (one per GPU)
          └── DTensorPolicyWorkerV2 (rank 7) — GPU 7

Inference Serving (vLLM):
  └── uv run python -m vllm.entrypoints.openai.api_server
      ├── APIServer (main process)
      ├── EngineCore_DP0 (engine process)
      ├── Worker_TP0 (tensor parallel worker — GPU 0)
      └── Worker_TP1 (tensor parallel worker — GPU 1)

Environment Orchestration (NeMo-Gym):
  └── ng_run (Ray-based)
      ├── policy_model server (Responses API → Chat Completions conversion)
      ├── user_model server (OpenAI API proxy for user simulator)
      ├── patronus_dialog_agent (multi-turn dialog orchestrator)
      └── patronus_dialog (environment + reward computation)

Rollout Collection:
  └── ng_collect_rollouts (Ray task)
      └── Makes HTTP calls to NeMo-Gym servers above
```

### 1.2 The GPU Abstraction That Matters

**The critical insight**: `nvidia-smi` and process-level GPU usage are **two different views** that frequently disagree.

- **`nvidia-smi` shows memory allocation**, not process ownership. A GPU can show 75GB used with zero processes listed.
- **GPU processes** are tracked by the CUDA runtime, not the kernel. When a process dies uncleanly (SIGKILL, OOM kill, Ray actor death), the CUDA context may persist as a **zombie GPU allocation**.
- **`CUDA_VISIBLE_DEVICES`** maps logical GPU indices to physical ones. A process seeing "GPU 0" might physically be on GPU 4. Always check the mapping.

```bash
# What nvidia-smi shows (memory allocation view):
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
# Result: GPU 0 shows 75207 MiB used, but no processes listed

# What's ACTUALLY using the GPU (process view):
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
# May return nothing even when memory is occupied — zombie allocation
```

**What doesn't matter for debugging:**
- GPU utilization percentage (0% utilization with 75GB used is normal for idle-but-allocated)
- GPU temperature, power draw (infrastructure concerns, not process debugging)
- nvidia-smi's "Processes" section (unreliable for zombies)

**What matters:**
- Memory used vs. total (tells you if a GPU is occupied)
- Which PID originally allocated (may be dead now)
- Which Ray actors or torch distributed ranks are supposed to be on which GPU

### 1.3 Process Naming Conventions

Different frameworks name their GPU processes differently:

| Framework | Process Name in `ps aux` | GPU Usage |
|-----------|-------------------------|-----------|
| NeMo-RL training | `DTensorPolicyWorkerV2` | 1 GPU per rank |
| NeMo-RL (Megatron) | `MegatronPolicyWorker` | 1 GPU per rank |
| vLLM server | `VLLM::EngineCore` | All TP GPUs |
| vLLM workers | `Worker_TP0`, `Worker_TP1` | 1 GPU per TP rank |
| Ray worker | `ray::IDLE`, `ray::_env_builder` | Usually no GPU |
| NeMo-Gym servers | `ng_run` parent + Ray actors | No GPU (CPU-only for API models) |
| ng_collect_rollouts | `ng_collect_rollouts` | No GPU (HTTP client) |

---

## 2. Failure Modes & How to Diagnose Them

### 2.1 The Zombie GPU Process

**Symptom**: `nvidia-smi` shows GPU memory used, but `nvidia-smi`'s process list is empty and your new job can't allocate.

**Root cause**: A Ray actor or torch distributed process was killed (OOM, SIGKILL, parent death) without properly releasing its CUDA context. The GPU driver retains the memory allocation.

**Diagnosis**:
```bash
# Step 1: Confirm GPUs are occupied
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
# GPU 0: 75207 MiB (occupied)
# GPU 1: 0 MiB (free)

# Step 2: Find the zombie owner — nvidia-smi won't show it
# Search for known GPU-using process patterns:
ps aux | grep -E "VLLM::EngineCore|RayWorker|DTensorPolicy|Worker_TP|ray::" | grep -v grep

# Step 3: If Step 2 finds nothing, the process is truly dead but GPU memory leaked.
# Check for orphaned CUDA contexts:
ls /proc/*/fd 2>/dev/null | while read fd_dir; do
    pid=$(echo $fd_dir | cut -d'/' -f3)
    ls -la $fd_dir 2>/dev/null | grep nvidia > /dev/null && echo "PID $pid has nvidia FDs"
done

# Step 4: Nuclear option — if nothing else works:
# Kill ALL Ray processes (they're the usual culprits):
pkill -9 -f "ray::|raylet"
# Wait for GPU memory to release:
sleep 5
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

**Prevention**: Always use `kill -9` (SIGKILL) when stopping Ray-based processes. SIGTERM may not propagate to all actors.

### 2.2 vLLM Crashes During Weight Refit (RL-Specific)

**Symptom**: Training runs fine for 3-5 steps, then vLLM dies during weight synchronization. The error is typically CUDA OOM or a segfault in the vLLM EngineCore.

**Root cause**: NeMo-RL's GRPO periodically syncs updated model weights to vLLM's inference server. This temporarily doubles memory usage (old weights + new weights) and can OOM.

**Diagnosis**:
```bash
# Check if vLLM is still alive:
ps aux | grep "VLLM::EngineCore" | grep -v grep

# Check training logs for the refit error:
grep -i "error\|OOM\|CUDA\|killed" training.log | tail -10

# Check if the main training process is still running:
ps aux | grep "run_sft\|run_grpo" | grep -v grep
```

**Mitigation**:
- Set `save_period: 3` (checkpoint every 3 steps) so you don't lose progress
- Use auto-restart scripts that detect the crash and resume from checkpoint
- Reduce `gpu_memory_utilization` in vLLM config (0.85 instead of 0.90)

```bash
# Auto-restart pattern:
while true; do
    uv run python examples/run_grpo.py --config config.yaml
    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then break; fi
    echo "Crashed with exit code $EXIT_CODE, restarting..."
    # Kill any zombie GPU processes before restart
    ps aux | grep "VLLM::EngineCore\|RayWorker" | grep -v grep | awk '{print $2}' | xargs -r kill -9
    sleep 10
done
```

### 2.3 NeMo-Gym Server Startup Failures

**Symptom**: `ng_run` reports "Head server is not up yet (status: connection_error)" indefinitely, or servers start but immediately crash.

**Root cause #1**: Ray/UV runtime environment conflict on bare metal.
```bash
# Fix: Disable UV runtime env creation
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 ng_run "+config_paths=[...]"
```

**Root cause #2**: Previous Ray cluster still running.
```bash
# Diagnosis:
ray status  # Shows existing cluster
ps aux | grep raylet  # Find running raylets

# Fix:
ray stop --force
# Or kill all Ray processes:
pkill -9 -f "ray::|raylet|GCS"
```

**Root cause #3**: Port conflict from previous run.
```bash
# Check if the NeMo-Gym server ports are in use:
ss -tlnp | grep -E "8000|8001|8265"  # Common ports

# Find and kill the occupying process:
lsof -i :8000 | grep LISTEN
```

### 2.4 The Silent Loss-Zero Bug

**Symptom**: Training runs, loss prints as 0.0000 every step, no errors. Model learns nothing.

**Root causes** (we encountered all of these):

1. **Data samples truncated**: `max_total_sequence_length` too small → `sft_processor` sets `loss_multiplier=0.0` for all samples. The truncation code at `nemo_rl/data/processors.py:172` silently zeroes out samples that exceed the limit.

2. **HuggingFace datasets corrupting nested JSON**: When JSONL has a `tools` column with nested parameter schemas, HF `datasets` takes the union of all keys across records and pads with `null`. This inflates token counts (13K → 44K in our case). Fix: "bake" tool definitions into the system message text before saving.

3. **Developer role dropped by chat template**: NeMo-Gym uses `role="developer"` (OpenAI convention), but Qwen3's chat template silently drops it. The model never sees the system prompt. Fix: `replace_developer_role_with_system: true` in vllm_model config.

**Diagnosis**:
```bash
# Check if loss is zero:
grep "Loss:" training.log | head -5

# If all zeros, check if samples are being truncated:
# Add debug logging to sft_processor or check batch data:
# loss_multiplier=[0.0, 0.0, ...] means all samples truncated
# input_ids shape much smaller than expected = truncation happened
```

### 2.5 Context Overflow During Multi-Turn Dialog Evaluation

**Symptom**: Some eval tasks get 500 errors or abnormally low rewards. vLLM logs show `VLLMValidationError: input tokens + max_output_tokens > max_model_len`.

**Root cause**: `max_output_tokens` (per-turn generation cap) was set too high (16384), reserving half the context window. Once conversation history exceeded ~16K tokens, requests were rejected.

**Diagnosis**:
```bash
# Check vLLM logs for context overflow:
grep "VLLMValidationError\|input_tokens\|max_model_len" vllm.log

# Check actual per-turn output sizes in teacher traces:
# Real per-turn outputs are ~600 tokens max, not 16K
```

**Fix**: Set `max_output_tokens: 4096` (7x real max) and `--max-model-len 65536`.

---

## 3. The Process Lifecycle & Kill Strategies

### 3.1 Clean Shutdown Order

When switching between activities (training → serving → evaluation), processes must be killed in the right order:

```bash
# 1. Kill evaluation/collection scripts first (they're HTTP clients)
ps aux | grep "ng_collect\|eval_sft_step" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# 2. Kill NeMo-Gym servers (Ray actors)
ps aux | grep "ng_run" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# 3. Kill vLLM (releases GPU memory)
ps aux | grep -E "vllm|VLLM" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# 4. Kill training processes (releases GPU memory)
ps aux | grep -E "run_sft|run_grpo|DTensorPolicy" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# 5. Kill any remaining Ray processes
ps aux | grep "ray::" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# 6. Wait and verify GPUs are free
sleep 5
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

### 3.2 Selective Kill Patterns

```bash
# Kill only vLLM (keep training running):
ps aux | grep -E "vllm|VLLM::EngineCore" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# Kill only NeMo-Gym (keep vLLM running):
ps aux | grep "ng_run\|ng_collect" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# Kill training but NOT vLLM (switching from training to eval):
ps aux | grep -E "run_sft|DTensorPolicy|ray::" | grep -v grep | awk '{print $2}' | xargs -r kill -9
# CAUTION: Ray processes are shared — killing ray:: may kill NeMo-Gym too

# Kill everything GPU-related:
ps aux | grep -E "VLLM|DTensor|RayWorker|run_sft|run_grpo" | grep -v grep | awk '{print $2}' | xargs -r kill -9
```

### 3.3 The Zombie Hunt Procedure

When `nvidia-smi` shows occupied GPUs but you can't find the process:

```bash
# Step 1: Broad search for anything GPU-related
ps aux | grep -E "VLLM|DTensor|Megatron|RayWorker|ray::|torch|cuda" | grep -v grep

# Step 2: Check for processes with nvidia device files open
for pid in $(ls /proc/ | grep -E '^[0-9]+$'); do
    if ls -la /proc/$pid/fd 2>/dev/null | grep -q nvidia; then
        cmd=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
        echo "PID $pid: $cmd"
    fi
done

# Step 3: If nothing found, the zombie is a kernel-level CUDA context leak.
# Only way to free: kill ALL processes that ever touched the GPU
pkill -9 -f "ray"
pkill -9 -f "python"  # Nuclear option — kills everything Python
sleep 10
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# Step 4: If GPUs still occupied after killing all Python processes,
# you may need to reset the GPU:
nvidia-smi --gpu-reset -i 0  # Reset GPU 0 (DANGEROUS — can crash the node)
```

### 3.4 Process Identification Cheat Sheet

```bash
# "What's using GPU 0?"
nvidia-smi -i 0  # Check memory and listed processes

# "Is training still running?"
ps aux | grep "run_sft\|run_grpo" | grep -v grep

# "Is vLLM serving?"
curl -s http://localhost:8000/v1/models | python3 -c "import json,sys; print(json.load(sys.stdin))"

# "Is NeMo-Gym up?"
grep "All.*servers ready" ng_run.log  # Check the log

# "Why did my job crash?"
grep -E "error|Error|OOM|CUDA|killed|Traceback" job.log | tail -20

# "What's the PID of the stuck ng_collect_rollouts?"
ps aux | grep "ng_collect" | grep -v grep

# "How many DTensor workers are alive?"
ps aux | grep "DTensorPolicy" | grep -v grep | wc -l
# Should equal gpus_per_node (e.g., 8)
```

---

## 4. Environment Variables That Control Process Behavior

```bash
# CRITICAL: Skip venv creation in NeMo-RL (avoids build errors on bare metal)
NEMO_RL_PY_EXECUTABLES_SYSTEM=1

# CRITICAL: Fix NeMo-Gym Ray/UV runtime conflict
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

# CRITICAL: Fix nvjitlink symbol errors
LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH}

# Prevent HuggingFace Hub downloads during training
HF_HUB_OFFLINE=1

# Control which GPUs a process sees
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Ray temp directory (avoid /tmp filling up)
RAY_TMPDIR=/workspace/yoshinari/tmp/ray

# Ray log rotation (prevent log explosion)
RAY_ROTATION_MAX_BYTES=754974720
RAY_ROTATION_BACKUP_COUNT=3
```

---

## 5. Multi-Node Considerations

### 5.1 Process Synchronization Across Nodes

When running multi-node training (e.g., 2× 8-GPU nodes), the process landscape doubles. Each node has its own set of DTensor workers, and they communicate via NCCL.

**Key difference**: On multi-node, a crash on node 2 may leave node 1's processes running with NCCL timeouts. You must kill on BOTH nodes.

```bash
# Kill on all nodes:
ssh node-1 "pkill -9 -f 'DTensorPolicy|ray::'"
ssh node-2 "pkill -9 -f 'DTensorPolicy|ray::'"
```

### 5.2 File Sync Requirements

- Model weights must be on shared storage or synced to each node
- The repo + venv must be identical on all nodes
- Environment variables must be set on all nodes

---

## 6. Reasoning Loops & Debugging Heuristics

### 6.1 The "GPU Occupied But Nothing Running" Loop

```
1. nvidia-smi shows GPU occupied → 
2. ps aux | grep GPU-keywords finds nothing →
3. Check for Ray zombie actors: ps aux | grep "ray::" →
4. If found: kill -9 them, wait 5s, recheck nvidia-smi →
5. If NOT found: check /proc/*/fd for nvidia device files →
6. If found: kill those PIDs →
7. If nothing works: pkill -9 -f python, wait 10s →
8. If STILL occupied: nvidia-smi --gpu-reset (last resort)
```

### 6.2 The "Training Started But Loss Is Wrong" Loop

```
1. Loss is 0.0000 →
2. Check if data loaded: grep "samples" log → 
3. If samples loaded but loss=0: check sample_mask/loss_multiplier →
4. If loss_multiplier=0: samples are being truncated →
5. Check actual token count vs max_seq_length →
6. If tokens < max_seq_length but still truncated: 
   the data pipeline is modifying tokens (HF datasets corruption) →
7. Compare raw JSON vs HF-loaded data → find the corruption →
8. Fix: bake problematic fields into text before saving to JSONL
```

### 6.3 The "Eval Scores Are Lower Than Expected" Loop

```
1. Reward is suspiciously low →
2. Check if system prompt is visible to model:
   - Is role "developer" or "system"? →
   - Does the chat template handle "developer"? →
3. Check if context is overflowing:
   - grep VLLMValidationError in vLLM logs →
   - Check max_output_tokens vs max_model_len budget →
4. Check if LoRA is actually loaded:
   - Compare logprobs at temperature=0 for base vs LoRA model →
5. Check if tool definitions are present and correct:
   - Compare training vs eval system prompts →
   - Verify tools parameter reaches the model →
6. Check reward components separately:
   - action_call_check (are tools being called?) →
   - db_check (are arguments correct?) →
   - stop_signal_check (does conversation end properly?)
```

### 6.4 The "Process Won't Die" Trap

**Trap**: Using `kill` (SIGTERM) instead of `kill -9` (SIGKILL) on Ray actors. Ray actors catch SIGTERM and may hang indefinitely waiting for graceful shutdown.

**Trap**: Killing the parent `ng_run` process but not the Ray actors it spawned. The actors become orphans and keep running.

**Trap**: Killing vLLM's APIServer PID but not the EngineCore. The engine keeps the GPU occupied.

**Rule**: Always use `kill -9` and always kill by searching for the actual GPU-using process names, not just parent PIDs.

---

## 7. Common Command Reference

```bash
# === GPU Status ===
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

# === Find GPU Processes ===
ps aux | grep -E "VLLM::EngineCore|DTensorPolicy|RayWorker|Worker_TP" | grep -v grep

# === Kill All GPU Users ===
ps aux | grep -E "VLLM|DTensor|Megatron|RayWorker|ray::" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# === Verify Clean State ===
sleep 5 && nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# === Check If Service Is Running ===
curl -s http://localhost:8000/v1/models  # vLLM
grep "All.*servers ready" ng_run.log     # NeMo-Gym

# === Check Training Progress ===
grep -E "Loss:|Step|Epoch" training.log | tail -10

# === Check Eval Progress ===
grep "Task.*28" eval.log | tail -5
```

---

## 8. Realistic Process State Examples

### 8.1 What `ps aux` Looks Like During an Active GRPO Training Run

```
root  877868  0.0  0.0 137216 43964 ?  Sl  12:45  0:00 uv run python examples/run_grpo.py --config config.yaml
root  877874  6.2  0.0 38285732 1382688 ?  Sl  12:45  1:06 /path/.venv/bin/python3 examples/run_grpo.py --config config.yaml
root  878033 39.5  0.1 116078924 3666936 ?  Sl  12:46  6:52 VLLM::EngineCore
root  890110  8.1  0.0 15284392 2151132 ?   Sl  12:47  0:45 ray::DTensorPolicyWorkerV2.__init__() (pid=890110, ip=172.20.0.2, actor_id=abc123)
root  890111  8.0  0.0 15284392 2151132 ?   Sl  12:47  0:44 ray::DTensorPolicyWorkerV2.__init__() (pid=890111, ip=172.20.0.2, actor_id=def456)
root  890112  7.9  0.0 15284392 2151132 ?   Sl  12:47  0:43 ray::DTensorPolicyWorkerV2.__init__() (pid=890112)
root  890113  8.1  0.0 15284392 2151132 ?   Sl  12:47  0:44 ray::DTensorPolicyWorkerV2.__init__() (pid=890113)
root  890114  8.0  0.0 15284392 2151132 ?   Sl  12:47  0:43 ray::DTensorPolicyWorkerV2.__init__() (pid=890114)
root  890115  7.8  0.0 15284392 2151132 ?   Sl  12:47  0:42 ray::DTensorPolicyWorkerV2.__init__() (pid=890115)
root  890116  8.2  0.0 15284392 2151132 ?   Sl  12:47  0:45 ray::DTensorPolicyWorkerV2.__init__() (pid=890116)
root  890117  7.9  0.0 15284392 2151132 ?   Sl  12:47  0:43 ray::DTensorPolicyWorkerV2.__init__() (pid=890117)
root  891000  0.4  0.0 199926840 177684 ?   Sl  12:48  0:05 /path/.venv/bin/python3 /path/.venv/bin/ng_run +config_paths=[...]
root  892000  0.0  0.0   5700  2136 ?       S   12:48  0:00 tee /path/training.log
```

### 8.2 What `nvidia-smi` Looks Like When Training Is Active

```
+-----------------------------------------------------------------------------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|=========================================================================================|
|   0  NVIDIA H100 80GB HBM3         On  | 00000000:1A:00.0 Off  |                    0 |
| N/A   45C    P0             358W / 700W |   75207MiB /  81559MiB |     67%      Default |
|   1  NVIDIA H100 80GB HBM3         On  | 00000000:3A:00.0 Off  |                    0 |
| N/A   43C    P0             312W / 700W |   71234MiB /  81559MiB |     62%      Default |
|   2  NVIDIA H100 80GB HBM3         On  | 00000000:4A:00.0 Off  |                    0 |
| N/A   42C    P0             298W / 700W |   71234MiB /  81559MiB |     58%      Default |
...
|   7  NVIDIA H100 80GB HBM3         On  | 00000000:9A:00.0 Off  |                    0 |
| N/A   41C    P0             287W / 700W |   71234MiB /  81559MiB |     55%      Default |
+-----------------------------------------------------------------------------------------+
```

### 8.3 What nvidia-smi Looks Like AFTER a Crash (Zombie State)

The training process died, but GPU memory is still allocated:

```
+-----------------------------------------------------------------------------------------+
|   0  NVIDIA H100 80GB HBM3         On  | 00000000:1A:00.0 Off  |                    0 |
| N/A   32C    P0              72W / 700W |   75207MiB /  81559MiB |      0%      Default |
|   1  NVIDIA H100 80GB HBM3         On  | 00000000:3A:00.0 Off  |                    0 |
| N/A   31C    P0              71W / 700W |   71234MiB /  81559MiB |      0%      Default |
...
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                           GPU Memory  |
|        No active processes found                                                        |
+-----------------------------------------------------------------------------------------+
```

**Notice**: 75GB used on GPU 0, 0% utilization, NO processes listed. This is the zombie state.

Meanwhile `ps aux` shows:
```
# The main training process is gone
# But some Ray workers may still be lingering:
root  890110  0.0  0.0 15284392 2151132 ?   Sl  12:47  0:45 ray::IDLE (pid=890110)
root  890111  0.0  0.0 15284392 2151132 ?   Sl  12:47  0:44 ray::IDLE (pid=890111)
```

These "ray::IDLE" processes are the zombies — they're no longer doing work but still hold CUDA contexts.

### 8.4 What `ps aux` Looks Like During Evaluation (vLLM + NeMo-Gym)

```
# vLLM server (GPU 0, or GPU 0+1 for TP=2)
root  2608856  0.0  0.0 137216 43940 ?  Sl  22:07  0:00 uv run python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-30B-A3B-Instruct-2507 --host 0.0.0.0 --port 8000 --max-model-len 65536 --tensor-parallel-size 2 --enable-lora --lora-modules sft-step50=/path/to/adapter
root  2608859  3.2  0.0 38427332 1411020 ?  Sl  22:07  5:05 /path/.venv/bin/python3 -m vllm.entrypoints.openai.api_server [same args]
root  2609000 39.5  0.1 116078924 3666936 ?  Sl  22:08  6:52 VLLM::EngineCore

# NeMo-Gym orchestration (NO GPUs — pure CPU/network)
root  2742044  0.4  0.0 199926852 177772 ?  Sl  22:22  0:20 /path/.venv/bin/python3 /path/.venv/bin/ng_run +config_paths=[...]

# Eval script (NO GPUs — just orchestrates ng_collect_rollouts calls)  
root  2755722  0.0  0.0   7480  3892 ?  S  22:22  0:00 bash /path/eval_sft_step.sh model-name /path/output.jsonl

# ng_collect_rollouts (NO GPUs — HTTP client to NeMo-Gym)
root  2755727 16.6  0.0 217464 113184 ?  Sl  22:22  0:01 /path/.venv/bin/python3 /path/.venv/bin/ng_collect_rollouts +agent_name=patronus_dialog_agent +input_jsonl_fpath=/tmp/task.jsonl +output_jsonl_fpath=/tmp/out.jsonl
```

### 8.5 The Correct Kill Sequence After a Crash

Given the zombie state in 8.3, here's the exact sequence:

```bash
# 1. First, try to find and kill the obvious suspects
$ ps aux | grep -E "VLLM::EngineCore|DTensorPolicy|RayWorker" | grep -v grep
root  890110  0.0  0.0 15284392 2151132 ?   Sl  12:47  0:45 ray::IDLE

$ kill -9 890110 890111 890112 890113 890114 890115 890116 890117

# 2. Wait for CUDA cleanup
$ sleep 5

# 3. Check if GPUs freed
$ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
0, 0 MiB       ← Success!
1, 0 MiB
...

# If GPUs STILL occupied after step 1-3:
# 4. Kill ALL ray processes
$ pkill -9 -f "ray::|raylet"
$ sleep 5

# 5. Kill any remaining Python processes holding GPU
$ for pid in $(ls /proc/ | grep -E '^[0-9]+$'); do
    if ls -la /proc/$pid/fd 2>/dev/null | grep -q nvidia; then
        echo "Killing PID $pid (has nvidia FD)"
        kill -9 $pid
    fi
done
$ sleep 5

# 6. Final verification
$ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
0, 0 MiB       ← All clear
```

### 8.6 Concurrent Processes That Must Coexist

Sometimes you need vLLM serving on some GPUs while training on others:

```bash
# vLLM on GPUs 0-1 (TP=2):
CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server --tensor-parallel-size 2 ...

# Training on GPUs 2-7:
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 python examples/run_sft.py ...
```

**Trap**: If you `kill -9` a Ray process without specifying which, you might kill Ray workers for BOTH the training and the serving. Always check the full command line before killing.

```bash
# WRONG: kills everything
pkill -9 -f "ray::"

# RIGHT: only kill training-related Ray workers
# First identify which PIDs belong to training vs serving:
ps aux | grep "ray::" | grep -v grep
# Then kill only the training PIDs
```

---

## 9. Summary of Traps & Their Fixes

| Trap | Symptom | Fix |
|------|---------|-----|
| Zombie GPU allocation | nvidia-smi shows used, no processes | Kill all ray/python processes, wait |
| Ray actor orphans | Parent dead but actors keep GPUs | Kill by process name pattern, not PID |
| SIGTERM doesn't work | Process hangs after kill | Always use `kill -9` |
| vLLM weight refit OOM | Crash every 3-5 RL steps | save_period=3, auto-restart, lower gpu_memory_utilization |
| HF datasets corruption | Loss=0.0, all samples truncated | Bake nested JSON into text fields |
| Developer role dropped | Model can't see system prompt | replace_developer_role_with_system: true |
| Context overflow | 500 errors on long conversations | Reduce max_output_tokens, increase max_model_len |
| UV runtime env conflict | NeMo-Gym servers won't start | RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 |
| nvjitlink symbol error | Import error on torch/vLLM | Set LD_LIBRARY_PATH to nvjitlink/lib |
| Port conflict | Server won't bind | Find and kill process on port, or use different port |

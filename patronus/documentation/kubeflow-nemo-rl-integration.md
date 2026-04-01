# Kubeflow Integration: NeMo RL as a Post-Training Framework

> **Summary:** This document describes integrating NVIDIA NeMo RL into `rl-platform-post-training` as a second training framework alongside Unsloth. The wrapper is algorithm-agnostic — it loads NeMo RL's native YAML config, resolves S3 paths, runs training as a subprocess, converts checkpoints to HuggingFace safetensors, and uploads results to S3. No Pydantic schemas, no per-algorithm trainers, no config translation.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [File Structure](#2-file-structure)
3. [Trainer Design](#3-trainer-design)
4. [Checkpoint Conversion](#4-checkpoint-to-safetensors-conversion-pipeline)
5. [Docker and CI](#5-docker-and-ci-strategy)
6. [CLI and Kubeflow Interface](#6-cli-and-kubeflow-interface)
7. [Local Testing](#7-local-testing)
8. [Reusable Components](#8-reusable-components)

---

## 1. Architecture Overview

### Framework Positioning

| Framework | Strengths | Scale |
|-----------|-----------|-------|
| **Unsloth** | Fast LoRA SFT/GRPO, single-GPU, simple setup | 1 GPU |
| **NeMo RL** (new) | GRPO, SFT, DPO, RM, distillation, eval; FSDP2/TP/PP/CP; Ray multi-node | 1 GPU to thousands |

**Supported algorithms via `run-training.sh`:** `sft`, `grpo_wordle`, `grpo_dialog`. The `grpo_codebase_exploration` algorithm is currently **disabled** (EKS nodes use containerd — no Docker daemon for MCP sandbox containers).

### Design Rationale

The wrapper adds three things on top of NeMo RL's native config:
1. **S3 path resolution** — download S3 URIs to local paths, upload results after
2. **Config mutation** — rewrite S3 paths in the loaded DictConfig to point at local downloads
3. **Checkpoint conversion** — convert DCP/Megatron checkpoints to HuggingFace safetensors

The wrapper runs **inside NeMo RL's Python environment** because it imports `nemo_rl.utils.config` (Hydra/OmegaConf) and `nemo_rl.utils.checkpoint` (PyTorch/NumPy) directly.

### End-to-End Flow

```mermaid
flowchart TD
    KF["Kubeflow Pipeline<br/>--config, --type, --s3-output, --nemo-rl-overrides"]

    subgraph Container["NeMo RL Container"]
        RUN["run.py → NemoRLTrainer"]
        S3D["S3Downloader"]
        NRL["uv run python examples/run_*.py<br/>--config /tmp/modified.yaml"]
        CONV["CheckpointConverter<br/>(DCP or Megatron → HF)"]
        S3U["S3Uploader"]
    end

    S3["Amazon S3"]

    KF --> RUN
    RUN --> S3D --> NRL --> CONV --> S3U --> S3
    S3 --> S3D
```

**Subprocess invocation model:** Load config via `load_config()` → scan for S3 URIs → download and rewrite → write temp YAML → shell out to `uv run python examples/run_*.py` → find best checkpoint via `CheckpointManager` → convert → upload.

---

## 2. File Structure

```
src/frameworks/nvidia_nemo_rl/
├── __init__.py
├── run.py                    # Entry point: argparse, delegates to trainer
├── trainer.py                # Single NemoRLTrainer (all algorithms)
└── checkpoint_converter.py   # Wraps convert_dcp_to_hf.py / convert_megatron_to_hf.py

Dockerfile.nemo_rl            # FROM NeMo RL GPU image, adds plumbing layer
docker-compose.nemo_rl.yaml   # GPU compose for local dev
.github/workflows/build-image-nemo-rl.yaml
VERSION.nemo_rl
```

No `configs/` directory — NeMo RL YAML configs used directly. No per-algorithm trainers.

---

## 3. Trainer Design

### Direct Imports from NeMo RL

```python
from nemo_rl.utils.config import load_config, parse_hydra_overrides, register_omegaconf_resolvers
from nemo_rl.utils.checkpoint import CheckpointManager
from omegaconf import OmegaConf
```

### `NemoRLTrainer.train()` Flow

```python
class NemoRLTrainer:
    ENTRY_POINTS = {
        "sft": "examples/run_sft.py",
        "grpo": "examples/run_grpo.py",
        "dpo": "examples/run_dpo.py",
        "rm": "examples/run_rm.py",
        "distillation": "examples/run_distillation.py",
        "eval": "examples/run_eval.py",
        "vlm_sft": "examples/run_vlm_sft.py",
        "vlm_grpo": "examples/run_vlm_grpo.py",
    }

    def train(self, config_path, training_type, s3_output, overrides):
        # 1. Register OmegaConf resolvers (${mul:...}, ${max:...})
        register_omegaconf_resolvers()
        # 2. Load config with YAML inheritance
        cfg = load_config(local_config_path)
        # 3. Apply Hydra-style overrides
        if overrides:
            cfg = parse_hydra_overrides(cfg, overrides)
        # 4. Scan DictConfig for S3 URIs — download and rewrite
        self._resolve_s3_paths(cfg)
        # 5. Force checkpoint_dir to local scratch
        OmegaConf.update(cfg, "checkpointing.checkpoint_dir", "/tmp/nemo_rl_checkpoints", force_add=True)
        # 6. Write modified config, run subprocess
        subprocess.run(["uv", "run", "python", str(entry_point), "--config", str(tmp_config)], check=True)
        # 7. Find best checkpoint, convert to HF, upload
        manager = CheckpointManager(ckpt_cfg)
        best_ckpt = manager.get_best_checkpoint_path() or manager.get_latest_checkpoint_path()
        self._converter.convert(Path(best_ckpt), hf_model_dir)
        self._s3_uploader.upload_directory(hf_model_dir, prefix=f"{s3_output}/model/")
```

### S3-Interceptable Config Fields

| DictConfig Path | Description | Used by |
|-----------------|-------------|---------|
| `policy.model_name` | Model weights path | All algorithms |
| `teacher.model_name` | Teacher model | Distillation |
| `generation.model_name` | Generation model | Eval |
| `data.train.data_path` | Training dataset | All except Eval |
| `data.validation.data_path` | Validation dataset | All except Eval |
| `data.val_data_paths.*` | Multiple validation datasets | DPO, RM |
| `data.default.prompt_file` | System prompt template | SFT, GRPO, Distillation |
| `data.default.system_prompt_file` | System prompt file | SFT, GRPO, Distillation |
| `data.prompt_file` / `data.system_prompt_file` | Prompt files (eval) | Eval |

The scanner uses `OmegaConf.select()` to safely access nested keys, downloads S3 URIs via `S3Downloader`, and rewrites paths in-place.

### Limitations

- **No streaming output**: Training subprocess output captured on completion, not streamed in real-time.
- **No checkpoint resume from S3**: Resume is handled internally via `checkpointing.checkpoint_dir`.
- **No partial upload**: If conversion or upload fails, checkpoint remains on local disk only.

---

## 4. Checkpoint-to-Safetensors Conversion Pipeline

NeMo RL saves in **DCP format** (DTensor) or **Megatron Core format**. Neither is directly usable as HuggingFace. The converter produces standard HF safetensors.

### Checkpoint Layout

```
<checkpoint_dir>/step_N/
├── training_info.json     # Algorithm-specific metrics
├── config.yaml            # Full NeMo RL config snapshot
└── policy/
    ├── weights/           # DCP or Megatron checkpoint
    ├── optimizer/         # Optimizer state
    └── tokenizer/
```

### Conversion Commands

**DTensor (default):**
```bash
uv run python examples/converters/convert_dcp_to_hf.py \
    --config <step_N>/config.yaml \
    --dcp-ckpt-path <step_N>/policy/weights/ \
    --hf-ckpt-path /tmp/hf_model/
```

**Megatron Core:**
```bash
uv run --extra mcore python examples/converters/convert_megatron_to_hf.py \
    --config <step_N>/config.yaml \
    --megatron-ckpt-path <step_N>/policy/weights/iter_0000000 \
    --hf-ckpt-path /tmp/hf_model/
```

### CheckpointConverter Module

```python
class CheckpointConverter:
    def detect_backend(self, checkpoint_path: Path) -> str:
        """Check megatron_cfg.enabled in config.yaml → 'megatron' or 'dtensor'."""

    def convert(self, checkpoint_path: Path, output_dir: Path) -> Path:
        """Auto-detect backend and run the appropriate converter subprocess."""
```

Output: standard HF directory (`config.json`, `*.safetensors`, tokenizer files) — same format as Unsloth's merged output.

---

## 5. Docker and CI Strategy

### Dockerfile.nemo_rl

```dockerfile
FROM nemo-rl:latest AS base
# Inherits full GPU environment (CUDA, PyTorch, Ray, vLLM, Hydra, OmegaConf)
WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --no-dev --frozen --no-install-project || uv sync --no-dev --no-install-project
COPY src/utils/ src/adapters/ src/logger.py src/frameworks/nvidia_nemo_rl/ /app/src/
ENV NEMO_RL_HOME=/opt/nemo-rl
ENTRYPOINT ["python", "-m", "src.frameworks.nvidia_nemo_rl.run"]
```

| Decision | Rationale |
|----------|-----------|
| Inherit from NeMo RL image | Avoids rebuilding ~50 GB GPU env |
| Lightweight `uv sync` | Only adds `boto3`, `loguru` |
| `NEMO_RL_HOME` env var | Works in Docker (baked) and locally (override) |
| No `COPY configs/` | Configs passed at runtime via `--config` |

### CI Workflow

Triggers on changes to `src/frameworks/nvidia_nemo_rl/**`, `Dockerfile.nemo_rl`, or `VERSION.nemo_rl`. Builds and pushes to ECR with tags: `nvidia-nemo-rl-{version}`, `nvidia-nemo-rl-{timestamp}`, `nvidia-nemo-rl-latest`.

---

## 6. CLI and Kubeflow Interface

### CLI Synopsis

```
python -m src.frameworks.nvidia_nemo_rl.run \
    --config <path-or-s3-uri>       # Native NeMo RL YAML config
    --type <training-type>          # sft | grpo | dpo | rm | distillation | eval | vlm_sft | vlm_grpo
    --s3-output <s3-uri>            # Optional: upload prefix for model + metrics
    --nemo-rl-overrides <str>       # Optional: space-separated Hydra-style overrides
```

### Kubeflow Component

```python
@dsl.component(base_image="{ECR_URI}/rl-platform-post-training:nvidia-nemo-rl-latest")
def nemo_rl_training(config_uri: str, training_type: str, s3_output: str = "", nemo_rl_overrides: str = "") -> str:
    cmd = ["python", "-m", "src.frameworks.nvidia_nemo_rl.run", "--config", config_uri, "--type", training_type]
    if s3_output: cmd.extend(["--s3-output", s3_output])
    if nemo_rl_overrides: cmd.extend(["--nemo-rl-overrides", nemo_rl_overrides])
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
```

### Example Invocations

```bash
# SFT
python -m src.frameworks.nvidia_nemo_rl.run \
    --config $NEMO_RL_HOME/examples/configs/sft.yaml --type sft \
    --s3-output s3://ml-platform/experiments/ns/training/run_id/ \
    --nemo-rl-overrides "policy.model_name=Qwen/Qwen2.5-0.5B sft.max_num_steps=60"

# GRPO on 2 nodes
python -m src.frameworks.nvidia_nemo_rl.run \
    --config $NEMO_RL_HOME/examples/configs/grpo_math_1B.yaml --type grpo \
    --nemo-rl-overrides "cluster.num_nodes=2 cluster.gpus_per_node=8"

# Eval only
python -m src.frameworks.nvidia_nemo_rl.run \
    --config $NEMO_RL_HOME/examples/configs/evals/eval.yaml --type eval \
    --nemo-rl-overrides "generation.model_name=Qwen/Qwen2.5-Math-7B-Instruct"
```

---

## 7. Local Testing

| Environment | `NEMO_RL_HOME` |
|-------------|----------------|
| Docker | `/opt/nemo-rl` |
| Local dev | `/home/bartek/patronusai/repositories/nvidia-nemo/nvidia-nemo-rl` |
| CI | Set via env var |

```bash
# Setup
export NEMO_RL_HOME=/home/bartek/patronusai/repositories/nvidia-nemo/nvidia-nemo-rl
cd $NEMO_RL_HOME && uv sync --frozen --all-extras --all-groups

# Run SFT locally (no S3)
cd /path/to/rl-platform-post-training
python -m src.frameworks.nvidia_nemo_rl.run \
    --config $NEMO_RL_HOME/examples/configs/sft.yaml --type sft \
    --nemo-rl-overrides "policy.model_name=Qwen/Qwen2.5-0.5B sft.max_num_steps=20 cluster.gpus_per_node=1"

# Test checkpoint conversion separately
cd $NEMO_RL_HOME
uv run python examples/converters/convert_dcp_to_hf.py \
    --config results/sft/step_60/config.yaml \
    --dcp-ckpt-path results/sft/step_60/policy/weights/ \
    --hf-ckpt-path /tmp/hf_model/
```

---

## 8. Reusable Components

### From `rl-platform-post-training`

| Component | Path | Purpose |
|-----------|------|---------|
| `S3Downloader` | `src/utils/storage/s3_downloader.py` | Download with ETag-based caching |
| `S3Uploader` | `src/utils/storage/s3_uploader.py` | Upload model directory and metrics |
| `logger` | `src/logger.py` | Loguru-based logging |

### From `nvidia-nemo-rl` (Python Imports)

| Component | Import Path | Purpose |
|-----------|------------|---------|
| `load_config()` | `nemo_rl.utils.config` | YAML with inheritance resolution |
| `parse_hydra_overrides()` | `nemo_rl.utils.config` | Hydra-style CLI overrides |
| `register_omegaconf_resolvers()` | `nemo_rl.utils.config` | `${mul:...}`, `${max:...}` resolvers |
| `CheckpointManager` | `nemo_rl.utils.checkpoint` | Best/latest checkpoint, training_info, top-k cleanup |

### NeMo RL Entry Point Convention

All entry points follow: `uv run python examples/run_<algo>.py --config <yaml> [hydra-style-overrides...]`
- Only existing config keys can be overridden (struct mode)
- `run_eval.py` uses `OmegaConf.from_cli()` instead of `parse_hydra_overrides()` but same user-facing syntax

# Container Build Guide: NeMo RL

Source: `docker/Dockerfile` (production-ready, multi-stage)
Base image: `nvcr.io/nvidia/cuda-dl-base:25.05-cuda12.9-devel-ubuntu24.04`
GPU targets: Hopper (H100/H200) + Blackwell (B200) — `TORCH_CUDA_ARCH_LIST="9.0 10.0"`

---

## 1. Quick Start: Run

All commands require `--gpus all --shm-size=64g` (PyTorch DataLoader + NCCL shared memory).

**SFT:**
```bash
docker run --gpus all --shm-size=64g --rm \
    -v $(pwd)/data:/opt/nemo-rl/data \
    -v $(pwd)/results:/opt/nemo-rl/results \
    nemo-rl:latest \
    uv run python examples/run_sft.py --config examples/configs/sft.yaml \
        data.train.data_path=/opt/nemo-rl/data/train.jsonl \
        checkpointing.checkpoint_dir=/opt/nemo-rl/results/sft
```

**GRPO:**
```bash
docker run --gpus all --shm-size=64g --rm \
    -v $(pwd)/results:/opt/nemo-rl/results \
    -e WANDB_API_KEY=$WANDB_API_KEY \
    nemo-rl:latest \
    uv run python examples/run_grpo.py --config examples/configs/grpo_math_1B.yaml \
        checkpointing.checkpoint_dir=/opt/nemo-rl/results/grpo
```

**General pattern:**
```bash
docker run --gpus all --shm-size=64g --rm \
    -v /local/data:/opt/nemo-rl/data \
    -v /local/results:/opt/nemo-rl/results \
    -e HF_HOME=/hf_cache -v /local/hf_cache:/hf_cache \
    -e WANDB_API_KEY=... \
    nemo-rl:latest \
    uv run python examples/run_<algo>.py --config <yaml> [hydra-style-overrides...]
```

Never bake data, configs, checkpoints, or API tokens into the image — use volume mounts (`-v`) and runtime env vars (`-e`).

---

## 2. Quick Start: Build

Prerequisites: Docker with BuildKit (`docker buildx`), ~50 GB disk, internet access.
GPU drivers are only needed to *run* the container, not to build it.

### Local build (from a clone)

> **Laptop warning**: The build compiles CUDA C++ extensions from source (Transformer Engine, vLLM,
> FlashInfer). Without `MAX_JOBS`, build tools use all CPU cores and each job can consume 1-2 GB RAM.
> On a laptop this will OOM and freeze your system. Always pass `--build-arg MAX_JOBS=2` for local builds.

```bash
# Full image (all backends)
docker buildx build -f docker/Dockerfile --build-context nemo-rl=. --build-arg MAX_JOBS=2 --tag nemo-rl:latest .

# SFT + GRPO (skip SGLang)
docker buildx build -f docker/Dockerfile --build-context nemo-rl=. \
    --build-arg SKIP_SGLANG_BUILD=1 --build-arg MAX_JOBS=2 --tag nemo-rl:latest .

# Slim: SFT + GRPO on DTensor, Hopper only (no SGLang, mcore, Blackwell, Nsight, CMake)
docker buildx build -f docker/Dockerfile.slim --build-context nemo-rl=. --build-arg MAX_JOBS=2 --tag nemo-rl:slim .

# SFT only (skip vLLM + SGLang)
docker buildx build -f docker/Dockerfile --build-context nemo-rl=. \
    --build-arg SKIP_VLLM_BUILD=1 --build-arg SKIP_SGLANG_BUILD=1 --build-arg MAX_JOBS=2 --tag nemo-rl:sft-only .
```

### Remote build (no local clone)

The `scratch` stage fetches source directly from GitHub via `ADD`. No clone needed.

```bash
docker buildx build -f docker/Dockerfile \
    --build-arg NRL_GIT_REF=main \
    --build-arg SKIP_SGLANG_BUILD=1 \
    --tag nemo-rl:latest \
    https://github.com/NVIDIA-NeMo/RL.git
```

Pin with `--build-arg NRL_GIT_REF=r0.3.0` (tag) or `NRL_GIT_REF=abc1234` (commit).

### Remote build + push to ECR (no local clone)

```bash
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin {id}.dkr.ecr.us-east-1.amazonaws.com

docker buildx build -f docker/Dockerfile \
    --build-arg NRL_GIT_REF=main \
    --build-arg SKIP_SGLANG_BUILD=1 \
    --tag {id}.dkr.ecr.us-east-1.amazonaws.com/rl/nvidia-nemo-rl:v2026-02-20 \
    --push \
    https://github.com/NVIDIA-NeMo/RL.git
```

---

## 3. Build Args Reference

| Build Arg | Default | Effect |
|-----------|---------|--------|
| `NRL_GIT_REF` | `main` | Git ref to fetch from GitHub (branch, tag, or commit SHA) |
| `SKIP_SGLANG_BUILD` | unset | Skip SGLang backend (~15 min, ~2 GB saved) |
| `SKIP_VLLM_BUILD` | unset | Skip vLLM backend (breaks GRPO — only use for SFT-only images) |
| `MAX_JOBS` | auto | Limit parallel compilation jobs (set to `1` if OOM during build) |
| `NVTE_BUILD_THREADS_PER_JOB` | auto | Limit TransformerEngine build threads (set to `1` if OOM) |
| `BUILD_CUSTOM_VLLM` | unset | Build vLLM from source (requires `_URL` and `_REF` args) |
| `BUILD_CUSTOM_FLASHINFER` | unset | Build FlashInfer from source (requires `_URL` and `_REF` args) |
| `BASE_IMAGE` | `nvcr.io/nvidia/cuda-dl-base:25.05-...` | Override base CUDA image |

---

## 4. Dockerfile Internals

Four-stage multi-stage build:

| Stage | Base | What it does |
|-------|------|-------------|
| `nemo-rl` | `scratch` | Clones repo from GitHub (`ADD --keep-git-dir=true`). Override with `--build-context nemo-rl=.` for local source. |
| `base` | `${BASE_IMAGE}` | System packages (jq, curl, git, rsync, vim, nsight-systems-cli), CMake 3.31.1, uv 0.9.7, Python 3.12 |
| `hermetic` | `base` | Installs all Python deps via `uv sync` per extra. Heaviest stage (~30+ min). |
| `release` | `hermetic` | Copies source to `/opt/nemo-rl`, prefetches Ray worker venvs, generates fingerprint |

### Python extras installed in `hermetic` stage

```
uv sync --locked --no-install-project                     # core (always)
uv sync --locked --extra vllm --no-install-project        # conditional: SKIP_VLLM_BUILD
uv sync --locked --extra sglang --no-install-project      # conditional: SKIP_SGLANG_BUILD
uv sync --locked --extra mcore --no-install-project       # always (no skip arg)
uv sync --locked --extra automodel --no-install-project   # always (no skip arg)
uv sync --locked --all-groups --no-install-project        # always (includes docs + dev)
```

| Extra | Key Packages |
|-------|-------------|
| Core | torch 2.9.0, ray, datasets, wandb, transformers, accelerate, pydantic |
| `vllm` | vLLM 0.11.2, cuda-python, deep_gemm, deep_ep |
| `sglang` | SGLang 0.5.7, sgl-kernel, xgrammar, torchao |
| `mcore` | transformer-engine 2.8.0, megatron-core, megatron-bridge, flash-attn, deep_ep |
| `automodel` | nemo-automodel, transformer-engine 2.8.0, flash-attn, mamba-ssm, causal-conv1d, nv-grouped-gemm |

3rdparty submodules (Megatron-LM, Megatron-Bridge, Automodel, Gym) are installed as editable workspace packages.

### Why `devel` base image (not `runtime`)

The build compiles CUDA extensions from source (TransformerEngine, FlashAttention, DeepEP, sgl-kernel) which require CUDA headers and `nvcc`.

---

## 5. Slim Build: SFT + GRPO Only

`docker/Dockerfile.slim` is a standalone Dockerfile purpose-built for SFT + GRPO on DTensor with Hopper GPUs. It removes SGLang, Megatron Core, Blackwell arch, Nsight, CMake, and docs/dev groups — saving ~30 min build time and ~6 GB image size.

### What's included vs. removed

| Component | Slim? | Savings |
|-----------|-------|---------|
| Core deps (Ray, PyTorch, transformers) | **Included** | — |
| `--extra vllm` | **Included** (GRPO generation) | — |
| `--extra automodel` | **Included** (LoRA / DTensor V2) | — |
| `--extra sglang` | Removed | ~15 min, ~2 GB |
| `--extra mcore` | Removed | ~15 min (TE C++ compile), ~3 GB |
| `--all-groups` (docs + dev) | Removed (build group only) | ~1 GB |
| CMake 3.31.1 | Removed | ~50 MB |
| Nsight Systems CLI | Removed | ~500 MB |
| Blackwell arch (`10.0`) | Removed (Hopper `9.0` only) | ~10 min build |

### Build commands

```bash
# Local source
docker buildx build -f docker/Dockerfile.slim --build-context nemo-rl=. --tag nemo-rl:slim .

# Remote source (no local clone)
docker buildx build -f docker/Dockerfile.slim \
    --build-arg NRL_GIT_REF=main \
    --tag nemo-rl:slim \
    https://github.com/NVIDIA-NeMo/RL.git

# Push to ECR
docker buildx build -f docker/Dockerfile.slim \
    --build-arg NRL_GIT_REF=main \
    --tag {id}.dkr.ecr.us-east-1.amazonaws.com/rl/nvidia-nemo-rl:v2026-02-20-slim \
    --push \
    https://github.com/NVIDIA-NeMo/RL.git

# SFT-only (also skip vLLM)
docker buildx build -f docker/Dockerfile.slim --build-context nemo-rl=. \
    --build-arg SKIP_VLLM_BUILD=1 --tag nemo-rl:sft-only .
```

### Risk assessment

| Removed | Risk | Mitigation |
|---------|------|------------|
| Megatron Core | Cannot use Megatron backend | DTensor configs only; megatron configs fail at import with clear error |
| Nsight | No `nsys` profiling | Install at runtime: `apt install nsight-systems-cli` |
| CMake | Cannot build SGLang at runtime | Irrelevant since SGLang is also removed |
| Docs/dev groups | No ruff/pre-commit in container | Use local dev for linting |
| Blackwell arch | No B200 GPU support | Use full `Dockerfile` if targeting Blackwell |

---

## 6. Remote Build Infrastructure

If you don't have Docker locally, build on remote infrastructure.

| Option | Setup | Build Time | Cost |
|--------|-------|------------|------|
| Any machine with Docker | Zero | ~30-60 min | Free |
| EC2 spot (`c5.4xlarge`, 200 GB) | 5 min | ~30 min | ~$0.25 |
| AWS CodeBuild (`BUILD_GENERAL1_LARGE`) | 10 min one-time | ~45 min | ~$0.50/build |

### EC2 spot (fire-and-forget)

```bash
aws ec2 run-instances \
  --image-id ami-0c02fb55956c7d316 \
  --instance-type c5.4xlarge \
  --instance-market-options '{"MarketType":"spot"}' \
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":200}}]' \
  --iam-instance-profile Name=ecr-push-role \
  --user-data "$(cat <<'USERDATA'
#!/bin/bash
set -euxo pipefail
yum install -y docker && systemctl start docker
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin {id}.dkr.ecr.us-east-1.amazonaws.com
docker buildx build -f docker/Dockerfile \
  --build-arg NRL_GIT_REF=main \
  --build-arg SKIP_SGLANG_BUILD=1 \
  --tag {id}.dkr.ecr.us-east-1.amazonaws.com/rl/nvidia-nemo-rl:v2026-02-20 \
  --push \
  https://github.com/NVIDIA-NeMo/RL.git
shutdown -h now
USERDATA
)"
```

IAM permissions needed: `ecr:GetAuthorizationToken`, `ecr:BatchCheckLayerAvailability`, `ecr:PutImage`, `ecr:InitiateLayerUpload`, `ecr:UploadLayerPart`, `ecr:CompleteLayerUpload`.

### AWS CodeBuild (reusable)

```bash
# One-time setup
aws codebuild create-project \
  --name nemo-rl-image-build \
  --source type=NO_SOURCE,buildspec="$(cat <<'EOF'
version: 0.2
phases:
  pre_build:
    commands:
      - aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin {id}.dkr.ecr.us-east-1.amazonaws.com
  build:
    commands:
      - >-
        docker buildx build -f docker/Dockerfile
        --build-arg NRL_GIT_REF=main
        --build-arg SKIP_SGLANG_BUILD=1
        --tag {id}.dkr.ecr.us-east-1.amazonaws.com/rl/nvidia-nemo-rl:v2026-02-20
        --push
        https://github.com/NVIDIA-NeMo/RL.git
EOF
)" \
  --environment type=LINUX_CONTAINER,computeType=BUILD_GENERAL1_LARGE,image=aws/codebuild/standard:7.0,privilegedMode=true \
  --service-role codebuild-ecr-role

# Trigger
aws codebuild start-build --project-name nemo-rl-image-build
```

---

## 7. Reference

### Container paths

| Path | Purpose |
|------|---------|
| `/opt/nemo-rl` | NeMo RL source (WORKDIR) |
| `/opt/nemo_rl_venv` | Main Python venv |
| `/opt/ray_venvs` | Pre-fetched Ray worker venvs |
| `/root/.cache/uv` | uv package cache |
| `/opt/nemo_rl_container_fingerprint` | Version fingerprint |

### Runtime environment variables

| Variable | Purpose |
|----------|---------|
| `HF_HOME` | HuggingFace cache dir (mount a volume) |
| `HF_TOKEN` | HuggingFace API token (gated models) |
| `WANDB_API_KEY` | Weights & Biases API key |
| `CUDA_VISIBLE_DEVICES` | Restrict visible GPUs |
| `NRL_FORCE_REBUILD_VENVS=true` | Force rebuild Ray worker venvs |
| `NRL_IGNORE_VERSION_MISMATCH=1` | Bypass container/code version check |
| `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64` | Help with OOM on models without FlashAttention2 |

### Extending the image

Pre-download a model to avoid runtime network dependency:
```dockerfile
FROM release AS with-model
RUN uv run python -c "from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B')"
```

### Troubleshooting

| Issue | Solution |
|-------|---------|
| OOM during build | `--build-arg MAX_JOBS=1 --build-arg NVTE_BUILD_THREADS_PER_JOB=1` |
| FlashAttention build failure | Verify `TORCH_CUDA_ARCH_LIST` matches target GPU |
| Container can't find GPUs | `--gpus all` + install `nvidia-container-toolkit` on host |
| "Fingerprint mismatch" at runtime | You mounted different code over `/opt/nemo-rl`; set `NRL_IGNORE_VERSION_MISMATCH=1` |
| Slow first run despite prefetch | Skipped backend during build; first use compiles on-the-fly |
| `ModuleNotFoundError: megatron` | Run `git submodule update --init --recursive` before build |
| Slow build context upload | Ensure `sandbox/`, `.idea/` are in `.dockerignore` |
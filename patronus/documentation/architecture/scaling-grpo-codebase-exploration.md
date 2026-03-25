# Scaling GRPO with the Codebase Exploration Gym: Architecture Analysis

**Date**: 2026-03-25
**Status**: Analysis / proposal
**Scope**: NeMo RL + NeMo Gym + Kubeflow on EKS

## 1. The Problem

GRPO training with the Codebase Exploration Gym is expensive per rollout. Each rollout spawns a Docker container, runs a multi-turn agent loop (up to 40 tool calls) against a code repository, and evaluates the result. With `num_prompts_per_step=4` and `num_generations_per_prompt=4`, that's 16 containers per training step — each taking 30-120 seconds to complete.

To train effectively, we need to scale up both the number of rollouts per step and the throughput of the generation engine. But the current architecture has a fundamental tension: **Ray and Kubeflow both want to orchestrate compute, but Ray is trapped inside a single Kubeflow pod.**

This document analyzes the current architecture, identifies bottlenecks, and proposes an alternative that cleanly separates the concerns of training, generation, and environment execution.

## 2. Current Architecture

### 2.1 The Full Stack

```
┌─ EKS Cluster (managed by Karpenter) ──────────────────────────────────────┐
│                                                                            │
│  ┌─ Kubeflow Pipeline (single task) ────────────────────────────────────┐  │
│  │                                                                      │  │
│  │  ┌─ EKS Pod (1 node, 1-8 GPUs) ──────────────────────────────────┐ │  │
│  │  │                                                                │ │  │
│  │  │  ┌─ NeMo RL Container ─────────────────────────────────────┐  │ │  │
│  │  │  │                                                          │  │ │  │
│  │  │  │  ┌─ Ray Cluster (single-node) ───────────────────────┐  │  │ │  │
│  │  │  │  │                                                    │  │  │ │  │
│  │  │  │  │  Ray Driver (training loop)                       │  │  │ │  │
│  │  │  │  │    ├─ Policy Workers (DTensor, GPU 0..N)          │  │  │ │  │
│  │  │  │  │    ├─ vLLM Worker (colocated, same GPUs)          │  │  │ │  │
│  │  │  │  │    └─ NemoGym Actor (Ray remote, CPU)             │  │  │ │  │
│  │  │  │  │         ├─ Head Server (FastAPI)                  │  │  │ │  │
│  │  │  │  │         ├─ Model Server proxy (FastAPI)           │  │  │ │  │
│  │  │  │  │         ├─ Resources Server (FastAPI)             │  │  │ │  │
│  │  │  │  │         └─ Agent Server (FastAPI, semaphore=5)    │  │  │ │  │
│  │  │  │  │              └─ Ray Remote Tasks (SPREAD)         │  │  │ │  │
│  │  │  │  │                   └─ Docker containers (MCP)      │  │  │ │  │
│  │  │  │  │                        └─ bash, read, list_dir    │  │  │ │  │
│  │  │  │  │                                                    │  │  │ │  │
│  │  │  │  └────────────────────────────────────────────────────┘  │  │ │  │
│  │  │  └──────────────────────────────────────────────────────────┘  │ │  │
│  │  └────────────────────────────────────────────────────────────────┘ │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Execution Flow per Training Step

```
1. Training loop selects batch of tasks (num_prompts_per_step * num_generations_per_prompt)
2. ray.get(nemo_gym.run_rollouts.remote(batch))        ← BLOCKING
   ├─ For each task in batch:
   │   ├─ HTTP POST to agent server /run
   │   │   ├─ Acquire semaphore (max concurrency)
   │   │   ├─ ray.remote(runner_ray_remote)
   │   │   │   ├─ docker run -i --rm <gym-image>       ← Container startup (~1-3s)
   │   │   │   ├─ MCP session over stdio
   │   │   │   ├─ Agent loop: model call → tool call → model call → ...  (up to 40 turns)
   │   │   │   │   └─ Each model call: HTTP → vLLM → tokens
   │   │   │   ├─ run_reward() → scalar score
   │   │   │   └─ docker rm -f
   │   │   └─ Release semaphore
   │   └─ Collect result
   └─ Post-process: tokenize, compute metrics
3. Compute GRPO advantages (group-relative baseline)
4. Forward + backward pass (policy gradient update)
5. Refit weights to vLLM (IPC/ZMQ for colocated)
6. Checkpoint, log, repeat
```

### 2.3 Roles of Each Layer

| Layer | Role | Scaling mechanism |
|-------|------|-------------------|
| **EKS / Karpenter** | Provisions GPU nodes on demand | Horizontal (more nodes) |
| **Kubeflow** | Schedules pipeline tasks, manages I/O (S3, secrets) | Task-level parallelism |
| **NeMo RL container** | Training loop, policy weights, generation engine | Vertical (bigger node) |
| **Ray** | Worker placement, GPU allocation, actor lifecycle | Horizontal within node |
| **NeMo Gym** | Rollout orchestration, server management | Async HTTP + semaphore |
| **Docker containers** | Isolated code execution environments | One per rollout |

## 3. The Scaling Tension

### 3.1 Ray is Confined to a Single Pod

Ray's strength is horizontal scaling across nodes. But in our setup, Ray runs entirely within one Kubeflow pod, which maps to one EKS node. This means:

- **Max GPUs**: 8 (largest single-node instance: g5.48xlarge / g6e.48xlarge)
- **Max CPU for Docker containers**: Whatever the node has minus what Ray workers and vLLM use
- **Max memory**: Node memory minus training/generation overhead
- **No cross-node communication**: Ray can't schedule workers on other nodes

The Kubeflow pipeline doesn't use Ray's multi-node capabilities at all. It treats the training job as a single opaque container.

### 3.2 Kubeflow and Ray Have Overlapping Roles

Both Kubeflow and Ray can:
- Schedule work across compute resources
- Manage worker lifecycle and fault tolerance
- Handle resource allocation (CPU, GPU, memory)

But they operate at different granularities and can't coordinate:

```
Kubeflow sees:  [==== one big pod ====]
Ray sees:       [worker0][worker1][worker2][gym_actor][docker][docker][docker]
```

Kubeflow doesn't know that Ray needs more nodes. Ray doesn't know that Kubeflow could provision them. The result: scaling is limited to what fits on a single node.

### 3.3 Docker-in-Docker Adds Overhead

Each rollout spawns and tears down a Docker container. With the current ECR image (`rl/gym-codebase-exploration`), this involves:
- Container creation (~0.5-1s)
- Process startup inside container (~1-2s)
- MCP server initialization (~0.5-1s)
- Repository archive extraction from `file_placements` (~1-3s depending on repo size)
- **Total overhead per rollout: ~3-7 seconds** before any model interaction begins

For 16 rollouts per step with `concurrency=5`, the container overhead alone is ~10-20 seconds per step. For production-scale batches (64+ rollouts), this compounds.

Additionally, Docker-in-Docker requires:
- Docker socket mount from EKS host node (security concern)
- Docker CLI installed in training container
- Host Docker daemon available and not resource-constrained

### 3.4 EKS Nodes Don't Have Docker (Blocker)

**This is not a theoretical concern — it's a confirmed blocker.** Modern EKS nodes (AL2023, Bottlerocket) use **containerd** as the container runtime. There is no Docker daemon and no `/var/run/docker.sock` on the host. Attempting to mount it via a hostPath PV fails with:

```
MountVolume.SetUp failed for volume "nvidia-nemo-rl-docker-socket-pv":
hostPath type check failed: /var/run/docker.sock is not a socket file
```

Furthermore, KFP v2's security context only exposes `runAsUser`/`runAsGroup`/`runAsNonRoot` — no `privileged` flag. The platform enforces `allowPrivilegeEscalation=false` and drops all capabilities. This means **Docker-in-Docker (running `dockerd` inside the training container) is also not possible** within the current KFP/EKS setup.

**Consequences:**
- The `DockerRuntime` in `runtimes.py` cannot work on Kubeflow/EKS
- The codebase exploration gym cannot spawn MCP sandbox containers from within the training pod
- The current monolithic architecture (Section 2) is fundamentally incompatible with the Kubeflow/EKS infrastructure
- **The hybrid or fully separated architecture (Sections 5-6) is required**, not just recommended

**Possible workarounds** (not yet implemented):
1. **Hybrid architecture** (Section 6): Deploy gym workers as a separate Kubernetes Deployment with Docker installed, receiving `/run` requests via HTTP from the training pod
2. **containerd runtime**: Add a `ContainerdRuntime` to `runtimes.py` using `ctr` or `nerdctl` (may be available on EKS nodes, needs investigation)
3. **Custom EKS node AMI**: Install Docker alongside containerd on GPU nodes (heavy infrastructure change)

## 4. Bottleneck Analysis

### 4.1 Where Does Time Go?

For a single training step with 16 rollouts (`num_prompts=4, num_gens=4`), the time budget is approximately:

| Phase | Time | Parallelism | Bottleneck |
|-------|------|-------------|------------|
| Docker container startup (x16) | 3-7s each | `concurrency=5` | Docker daemon, I/O |
| MCP agent loop (x16) | 30-120s each | `concurrency=5` | vLLM throughput |
| vLLM inference (per turn) | 0.5-3s | 1 (colocated) or N (dedicated) | GPU compute |
| Post-processing | 1-2s | 1 | CPU tokenization |
| GRPO forward+backward | 5-15s | DP across GPUs | GPU memory |
| Weight refitting | 2-5s | 1 | IPC/NCCL transfer |

**The dominant bottleneck is the agent loop**, which is gated by:
1. **vLLM throughput**: Colocated vLLM serves one request at a time per DP instance. With 5 concurrent agents each making 40 turns, that's up to 200 sequential model calls.
2. **Agent concurrency**: The semaphore limits to 5 concurrent `/run` requests. Increasing this helps only if vLLM can keep up.

### 4.2 Scaling Levers (Current Architecture)

| Lever | Effect | Limit |
|-------|--------|-------|
| Increase `concurrency` | More parallel Docker containers | CPU/memory on node, Docker daemon capacity |
| Increase `num_prompts_per_step` | More tasks per step | GPU memory for training batch |
| Increase `num_generations_per_prompt` | More rollouts per task | Same as above |
| Use dedicated vLLM | Separate GPU pool for generation | Max GPUs on single node (8) |
| Increase `max_model_len` | Longer trajectories | vLLM KV cache memory |
| Use async GRPO | Overlap generation with training | Implementation complexity |

### 4.3 What We Can't Scale (Current Architecture)

- **Beyond 8 GPUs**: Single-node limit
- **Beyond ~20 concurrent Docker containers**: Node CPU/memory, Docker daemon file descriptor limits
- **Beyond single vLLM instance throughput**: Colocated mode shares GPU; dedicated mode still limited to node GPUs
- **Rollout latency**: Each rollout takes 30-120s regardless of parallelism — we can only increase throughput, not latency

## 5. Alternative Architecture: Separated Concerns

The core insight: **training needs GPUs, rollout execution needs CPUs and Docker, and generation needs GPUs. These are three different resource profiles that don't need to live on the same node.**

### 5.1 Proposed Architecture

```
┌─ EKS Cluster ─────────────────────────────────────────────────────────────┐
│                                                                            │
│  ┌─ Kubeflow Pipeline ─────────────────────────────────────────────────┐  │
│  │                                                                      │  │
│  │  Task 1: Training Pod (GPU node)                                    │  │
│  │  ┌───────────────────────────────┐                                  │  │
│  │  │ NeMo RL (policy training)     │                                  │  │
│  │  │ DTensor workers on GPU 0..N   │──── Weight refit (NCCL) ──┐     │  │
│  │  │ GRPO loss computation         │                            │     │  │
│  │  └───────────┬───────────────────┘                            │     │  │
│  │              │ (S3: task batches)                              │     │  │
│  │              ▼                                                 ▼     │  │
│  │  Task 2: Generation Pod (GPU node)                                  │  │
│  │  ┌───────────────────────────────┐                                  │  │
│  │  │ vLLM (dedicated, N GPUs)      │◄── HTTP /v1/chat/completions    │  │
│  │  │ OpenAI-compatible HTTP API    │                                  │  │
│  │  │ Serves all gym worker pods    │                                  │  │
│  │  └───────────────────────────────┘                                  │  │
│  │              ▲                                                       │  │
│  │              │ (HTTP: model calls)                                   │  │
│  │              │                                                       │  │
│  │  Task 3: Gym Worker Pods (CPU nodes, horizontally scalable)         │  │
│  │  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐                │  │
│  │  │ Gym Worker 0  │ │ Gym Worker 1  │ │ Gym Worker N  │               │  │
│  │  │ ┌──────────┐  │ │ ┌──────────┐  │ │ ┌──────────┐  │              │  │
│  │  │ │Container │  │ │ │Container │  │ │ │Container │  │              │  │
│  │  │ │(MCP)     │  │ │ │(MCP)     │  │ │ │(MCP)     │  │              │  │
│  │  │ └──────────┘  │ │ └──────────┘  │ │ └──────────┘  │              │  │
│  │  │ ┌──────────┐  │ │ ┌──────────┐  │ │ ┌──────────┐  │              │  │
│  │  │ │Container │  │ │ │Container │  │ │ │Container │  │              │  │
│  │  │ │(MCP)     │  │ │ │(MCP)     │  │ │ │(MCP)     │  │              │  │
│  │  │ └──────────┘  │ │ └──────────┘  │ │ └──────────┘  │              │  │
│  │  └──────────────┘ └──────────────┘ └──────────────┘                │  │
│  │                                                                      │  │
│  │  Coordination: S3 (task queues) or Redis/SQS (message passing)      │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────┘
```

### 5.2 How It Works

**Phase 1 — Rollout Collection (parallel, CPU-heavy)**

1. Training pod writes a batch of task definitions (JSONL) to S3 or a shared queue.
2. Kubeflow spawns N gym worker pods on CPU-only nodes (cheap, no GPU needed).
3. Each worker pod:
   - Pulls tasks from the queue
   - Spawns Docker containers for MCP sandboxes (native Docker, no DinD needed)
   - Calls the dedicated vLLM pod via HTTP for model completions
   - Runs the agent loop (setup_task → tool calls → run_reward)
   - Writes completed rollout results (with rewards) back to S3
4. Training pod polls S3 for completed rollouts. Once the batch is full, proceeds to training.

**Phase 2 — Training (sequential, GPU-heavy)**

5. Training pod reads rollout results from S3.
6. Computes GRPO advantages, runs forward+backward pass, updates weights.
7. Refits weights to the dedicated vLLM pod via NCCL broadcast.
8. Repeat from Phase 1.

### 5.3 Key Advantages

| Aspect | Current (monolithic) | Proposed (separated) |
|--------|---------------------|---------------------|
| **Max GPU for training** | 8 (single node) | 8+ (multi-node DTensor) |
| **Max GPU for generation** | Shared with training | Dedicated pool, independently scalable |
| **Max rollout parallelism** | ~20 (node CPU/Docker limit) | 100+ (N CPU worker pods) |
| **Docker-in-Docker** | Required (security concern) | Not needed (gym pods run Docker natively) |
| **Ray confinement** | Trapped in single pod | Training pod only; gym pods are plain containers |
| **Cost efficiency** | GPU node idle during rollouts (colocated) | CPU nodes for rollouts, GPU nodes for training |
| **Fault isolation** | One crash kills everything | Gym worker crash doesn't affect training |

### 5.4 Cost Comparison (Illustrative)

For 64 rollouts per step, 1000 training steps:

**Current architecture** (g6e.48xlarge, 8x L40S):
- 8 GPUs occupied full time (training + generation + idle during rollouts)
- ~$30/hr * many hours = expensive GPU idle time during rollout collection

**Proposed architecture**:
- Training: 4x L40S (only during backward pass + refit) — ~$15/hr
- Generation: 2x L40S (dedicated vLLM, high utilization) — ~$8/hr
- Gym workers: 8x c5.4xlarge CPU pods (~$0.68/hr each = ~$5.4/hr total)
- Total: ~$28/hr, but rollouts finish 4-8x faster due to parallelism
- **Net effect**: same hourly cost, but 4-8x fewer hours

### 5.5 Implementation Path

This architecture maps cleanly to what Kubeflow already does well:

1. **Dedicated vLLM pod**: Already implemented in the Unsloth GRPO pipeline (`rl-platform-kubeflow/pipelines/post_training/frameworks/unsloth/grpo.py`). It deploys vLLM as a Kubernetes Deployment with a Service endpoint. The same pattern works here.

2. **Gym worker pods**: New Kubeflow tasks that run `patronus-nemo-gym-integrations` directly (no NeMo RL, no Ray). Each worker pod is a simple Python process that:
   - Reads task JSONL from S3
   - Spawns Docker containers for MCP
   - Calls the vLLM Service for model completions
   - Writes results to S3

3. **Training pod**: Simplified NeMo RL — no NeMo Gym actor, no internal Docker. Reads pre-collected rollouts from S3. Uses NeMo RL's existing offline training path or a lightweight adapter.

4. **Coordination**: S3-based (simplest) or SQS/Redis (lower latency). The training pod writes task batches, gym workers consume them, training pod reads results. Kubeflow task dependencies enforce ordering.

### 5.6 What Stays the Same

- NeMo RL's GRPO algorithm, loss functions, advantage estimation
- vLLM as the generation backend (just deployed as a separate pod)
- The MCP sandbox protocol (Docker + stdio + MCP tools)
- The codebase exploration gym image (`rl/gym-codebase-exploration`)
- Kubeflow for pipeline orchestration
- S3 for data and checkpoints
- EKS + Karpenter for node provisioning

### 5.7 What Changes

- NeMo Gym is no longer a Ray actor inside the training container
- Rollout collection happens in separate CPU pods
- Weight refitting uses NCCL broadcast (dedicated mode) instead of IPC (colocated)
- The training loop reads pre-collected rollouts instead of running them inline
- Docker runs natively in gym worker pods (no DinD, no socket mount)

## 6. Hybrid Approach: Minimal Changes

If the full separation is too large a change, a hybrid approach keeps the current NeMo RL + NeMo Gym integration but moves Docker execution outside the training pod:

```
┌─ Training Pod (GPU) ─────────────────────┐
│ NeMo RL + Ray + NeMo Gym                 │
│ Agent server calls external gym workers   │──── HTTP ────┐
│ instead of local Docker                   │              │
└───────────────────────────────────────────┘              │
                                                           ▼
┌─ Gym Worker Pool (CPU, Kubernetes Deployment) ───────────┐
│ HTTP server accepting /run requests                       │
│ Spawns Docker containers natively (no DinD)              │
│ Returns rollout results via HTTP response                 │
│ Horizontally scalable (HPA or Karpenter)                 │
└───────────────────────────────────────────────────────────┘
```

In this hybrid:
- The `PatronusMCPAgent.run()` method sends `/run` requests to an external HTTP endpoint instead of spawning local Docker containers via `runner_ray_remote`
- The external gym worker pool is a Kubernetes Deployment with N replicas, each running the `run_pgym_mcp_env` entrypoint
- The training pod no longer needs Docker CLI, Docker socket mount, or DinD
- vLLM stays colocated or dedicated within the training pod (no change)
- NeMo Gym's internal architecture is preserved (no refactoring needed)

This requires:
1. A new gym worker HTTP service (thin FastAPI wrapper around `run_pgym_mcp_env`)
2. Modifying `PatronusMCPAgent.run()` to call the external service instead of `runner_ray_remote`
3. A new Kubeflow task that deploys the gym worker Deployment before training starts
4. Kubeflow cleanup task to tear down the gym worker Deployment after training

## 7. Recommendation

**Start with the hybrid approach** (Section 6). It's the smallest change that eliminates the Docker-in-Docker problem and enables horizontal scaling of gym workers, while preserving the NeMo RL + NeMo Gym integration that already works.

**Key benefits of starting hybrid:**
- No changes to NeMo RL's training loop or GRPO algorithm
- No changes to NeMo Gym's rollout collection internals
- Docker runs natively in gym worker pods (no security concerns)
- Gym workers scale independently via Kubernetes HPA or replica count
- Training pod is simpler (no Docker CLI, no socket mount)
- Existing Kubeflow patterns from the Unsloth pipeline can be reused

**Migrate to full separation later** (Section 5) if:
- You need to scale beyond 8 GPUs for training (multi-node DTensor)
- You want to fully decouple rollout collection from training steps
- You need async GRPO with overlapped rollout collection and training
- The NeMo Gym Ray actor overhead becomes a bottleneck

## 8. Summary Table

| Architecture | Docker-in-Docker | Max Rollout Parallelism | Max GPUs | Gym Workers | Change Size |
|---|---|---|---|---|---|
| **Current (monolithic)** | Yes (security concern) | ~20 (node limit) | 8 | Inside training pod | N/A |
| **Hybrid (external gym workers)** | No | 100+ (K8s replicas) | 8 | Separate K8s Deployment | Small |
| **Full separation** | No | 100+ (K8s replicas) | 8+ (multi-node) | Separate K8s Deployment | Large |

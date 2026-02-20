# Ray Dashboard Guide for NeMo RL

> **Summary:** Web UI for monitoring NeMo RL training. Shows GPU utilization, worker status, placement groups, and logs. Default port: 8265.

---

## Quick Startup Checklist

1. **Overview tab**: All nodes active, GPUs available
2. **Jobs tab**: Training job is RUNNING
3. **Jobs tab > Placement Groups**: All PGs are CREATED (not PENDING)
4. **Actors tab**: All policy and generation workers are ALIVE
5. GPU utilization should be >80% during training

---

## Accessing the Dashboard

**Local:** Ray prints `http://127.0.0.1:8265` at startup.

**Multi-node (SLURM):** SSH tunnel to head node:
```bash
ssh -L 8265:localhost:8265 -N <head-node>
```

**Kubernetes:** `kubectl port-forward svc/<raycluster>-head-svc 8265:8265`

---

## Enabling/Disabling

```bash
RAY_INCLUDE_DASHBOARD=0 uv run python examples/run_sft.py ...  # Disable
RAY_INCLUDE_DASHBOARD=1 uv run python examples/run_sft.py ...  # Enable (default)
```

NeMo RL's `init_ray()` enables dashboard for new local clusters, disables when connecting to existing ones.

---

## Dashboard Views

### Overview

Cluster health: node status, CPU/GPU/memory utilization, recent jobs. Check first when training starts.

### Jobs

Running jobs, tasks, actors, placement groups, and task timeline. NeMo RL actor naming: `DTensorPolicyWorker-grp0-0` (tied group 0, rank 0), `VllmGenerationWorker-0-0` (PG 0, bundle 0). Download task timeline for [Perfetto UI](https://ui.perfetto.dev/) analysis.

### Cluster

Physical nodes, worker processes, GPU assignments. Verify GPU distribution and check for ghost workers from previous runs.

### Actors

All Ray actors with state (ALIVE/DEAD), GPU assignment, and node. Click for per-actor logs, task history, and resource usage. Check colocated workers share GPU indices.

### Metrics

Time-series graphs (requires Prometheus + Grafana). Watch for GPU utilization drops, memory growth, CPU spikes.

```bash
export RAY_GRAFANA_HOST="http://localhost:3000"
export RAY_PROMETHEUS_HOST="http://localhost:9090"
```

### Logs

Centralized viewer: `job-driver-*.log` (main script), `worker-*.log` (per-actor), `raylet.log`/`gcs_server.log` (Ray internals). Search for "Error", "CUDA", "OOM", "NCCL".

### Serve

Not used by NeMo RL training.

---

## Troubleshooting During Training

| Symptom | Where to Look | Likely Cause |
|---------|--------------|-------------|
| Hangs at "Initializing workers" | Actors tab — PENDING actors | Not enough GPUs |
| Hangs mid-step | Actor logs | NCCL timeout / deadlock |
| OOM | Actor logs, Metrics (memory) | Batch/sequence too large |
| Slow steps | Metrics (GPU util graph) | Data loading bottleneck, weight refitting overhead |
| Generation hangs | VllmGenerationWorker logs | vLLM engine error, KV cache failure |
| Weight refitting fails | Both actor logs | ZMQ error (colocated) or NCCL timeout (dedicated) |

---

## Tips

- **Actor profiling**: Actors tab → "Stack Trace" or "CPU Flame Graph" for running workers
- **Dead actor limit**: Default 100K. Configure with `RAY_maximum_gcs_destroyed_actor_cached_count`
- **Port conflicts**: `RAY_DASHBOARD_PORT=9999 uv run python ...`
- **Security**: Never expose publicly without authentication

---

## References

- [Ray Dashboard docs](https://docs.ray.io/en/latest/ray-observability/getting-started.html)
- [Collecting metrics](https://docs.ray.io/en/latest/cluster/metrics.html)
- NeMo RL: `docs/cluster.md`, `docs/debugging.md`

# MCP Sandbox Fails: Docker CLI Not Installed in Training Container

**Date**: 2026-03-25
**Affected configs**: All `grpo_codebase_exploration*.yaml` configs

## Error

```
FileNotFoundError: [Errno 2] No such file or directory
```

at `mcp/client/stdio/__init__.py:124` in `stdio_client` → `_create_platform_compatible_process` → `asyncio.create_subprocess_exec`. Every rollout fails with this error.

## Root cause

The `DockerRuntime.build_launch()` in `runtimes.py:47` creates the command `["docker", "run", "-i", "--rm", ...]` which is executed as a subprocess via `asyncio.create_subprocess_exec`. The `docker` CLI binary was not installed in the training container (`patronus/Dockerfile` based on `nvcr.io/nvidia/cuda-dl-base`).

The `FileNotFoundError` message doesn't include the command name, making it non-obvious that `docker` is the missing binary. The MCP client's `stdio_client` just tries to spawn the process and the OS raises `ENOENT`.

Additionally, the runtime was hardcoded as `"docker"` in `app.py:160` — there was no way to switch to `singularity` or `apptainer` via config.

## Resolution

**Files modified:**
- `patronus/Dockerfile` — added `docker.io` to the `apt-get install` list to install the Docker CLI
- `patronus/scripts/envs/codebase_exploration/dependencies/responses_api_agents/patronus_mcp_agent/app.py` — added `container_runtime` field to `PatronusMCPAgentConfig` (default: `"docker"`), replaced hardcoded `runtime="docker"` with `runtime=self.config.container_runtime`
- `patronus/scripts/envs/codebase_exploration/dependencies/resources_servers/patronus_mcp_agent/configs/patronus_mcp_agent.yaml` — added `container_runtime: docker`

**Kubeflow pipeline changes (in `rl-platform-kubeflow` repo):**

KFP v2's protobuf schema doesn't support `hostPath` volumes — an initial attempt to post-process the compiled YAML with `volumeMounts`/`volumes` fields failed with `unknown field "volumeMounts"`. The workaround uses a static PV+PVC backed by the host Docker socket:

- `manifests/docker-socket-pv.yaml` — new PersistentVolume + PersistentVolumeClaim that binds to `/var/run/docker.sock` on the host (apply once: `kubectl apply -f manifests/docker-socket-pv.yaml`)
- `pipelines/post_training/shared/config.py` — added `DOCKER_SOCKET_PVC_NAME` and `DOCKER_SOCKET_MOUNT_PATH` constants
- `pipelines/post_training/frameworks/nvidia_nemo_rl/training.py` — mounts Docker socket PVC via standard `kubernetes.mount_pvc()` API
- All compiled NeMo RL pipeline YAMLs recompiled

The Docker CLI in the training container communicates with the Docker daemon on the host via the PVC-mounted socket.

## Status: BLOCKED on EKS/Kubeflow

**The PVC-based Docker socket mount does not work on EKS.** Modern EKS nodes use containerd as the container runtime — there is no Docker daemon and no `/var/run/docker.sock` on the host. The PV mount fails with:

```
MountVolume.SetUp failed for volume "nvidia-nemo-rl-docker-socket-pv":
hostPath type check failed: /var/run/docker.sock is not a socket file
```

Additionally, KFP v2 enforces `allowPrivilegeEscalation=false` and drops all capabilities, so running a Docker daemon inside the training container (DinD) is also not possible.

**The codebase exploration gym cannot currently run on Kubeflow/EKS.** It works locally where Docker is available. For Kubeflow deployment, the hybrid architecture described in `patronus/documentation/architecture/scaling-grpo-codebase-exploration.md` (Sections 5-6) is required — gym workers must run in separate pods that have Docker access.

## How to use alternative runtimes

If the training environment uses Singularity or Apptainer instead of Docker:

1. Set `container_runtime: singularity` or `container_runtime: apptainer` in `patronus_mcp_agent.yaml`
2. Update `docker_image` to point to a Singularity/Apptainer image path instead of a Docker image tag
3. Ensure the corresponding CLI binary is installed in the training container

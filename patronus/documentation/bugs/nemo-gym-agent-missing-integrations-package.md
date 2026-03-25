# NeMo-Gym Agent Fails: Missing patronus-nemo-gym-integrations in Gym Workspace

**Date**: 2026-03-25
**Affected configs**: All `grpo_codebase_exploration*.yaml` configs
**Affected runs**: Both full fine-tuning and LoRA 1-GPU

## Error

```
error: Distribution not found at: file:///opt/nemo-rl/3rdparty/Gym-workspace/Gym/patronus-nemo-gym-integrations
RuntimeError: Process `patronus_mcp_simple_agent` finished unexpectedly!
```

The NeMo-Gym environment (`NemoGym.__init__`) starts successfully, but the `patronus_mcp_simple_agent` sub-process crashes during its venv setup because it can't find the `patronus-nemo-gym-integrations` package.

## Root cause

The agent's `requirements.txt` (`dependencies/responses_api_agents/patronus_mcp_agent/requirements.txt`) contains:

```
patronus-nemo-gym-integrations[mcp] @ file://../../patronus-nemo-gym-integrations
```

This relative path resolves from `3rdparty/Gym-workspace/Gym/responses_api_agents/patronus_mcp_agent/` to `3rdparty/Gym-workspace/Gym/patronus-nemo-gym-integrations`.

**What `run-training.sh` was doing before the fix:**
1. Copied 3 server directories into the Gym workspace
2. Installed `patronus-nemo-gym-integrations[mcp]` via `uv pip install` into the **driver's venv**

**What was missing:** NeMo-Gym's agent process creates its **own** venv and installs from `requirements.txt`. The `uv pip install` only affects the driver — the agent's venv never got the package because the source directory didn't exist at the expected relative path.

## Fix

Added a fourth `cp -r` in `run-training.sh` to copy the package into the Gym workspace root:

```bash
cp -r "$DEPS/patronus-nemo-gym-integrations" "$NEMO_GYM/"
```

This ensures `3rdparty/Gym-workspace/Gym/patronus-nemo-gym-integrations` exists when the agent's `requirements.txt` resolves the `../../patronus-nemo-gym-integrations` path.

Updated all manual setup instructions in README.md and documentation to include this step.

## Resolution

**Files modified:**
- `patronus/scripts/run-training.sh` — added `cp -r "$DEPS/patronus-nemo-gym-integrations" "$NEMO_GYM/"` after the existing three `cp -r` lines
- `patronus/scripts/envs/codebase_exploration/README.md` — added the fourth `cp -r` to both manual setup sections and the "What gets copied and why" table
- `patronus/documentation/envs/grpo-codebase-exploration.md` — added the fourth `cp -r` and updated the table from "three directories" to "four directories"

**Verified by:** re-running Kubeflow job — `patronus_mcp_simple_agent` venv setup now finds the package at the resolved relative path and installs successfully.

## Key insight

There are **two separate Python environments** at play:
1. **Driver venv** — where `run_grpo_codebase_exploration.py` runs (served by `uv pip install`)
2. **Agent venv** — created by NeMo-Gym for the `patronus_mcp_simple_agent` process (served by `requirements.txt` with relative paths)

Both need access to `patronus-nemo-gym-integrations`, but through different mechanisms.

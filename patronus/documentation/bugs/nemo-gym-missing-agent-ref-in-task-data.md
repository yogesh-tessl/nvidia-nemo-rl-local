# NeMo-Gym Rollout Collection Fails: Missing agent_ref in Task Data

**Date**: 2026-03-25
**Affected configs**: All `grpo_codebase_exploration*.yaml` configs

## Error

```
File ".../nemo_gym/rollout_collection.py", line 149, in _post_subroutine
    res = await server_client.post(server_name=row["agent_ref"]["name"], url_path="/run", json=row)
KeyError: 'agent_ref'
```

Training reaches rollout collection (model loads, vLLM starts, NeMo-Gym spins up) but crashes when trying to send `/run` requests to the agent server.

## Root cause

NeMo-Gym's `RolloutCollectionHelper.run_examples()` (the low-level interface used by NeMo RL's `NemoGym.run_rollouts()`) accesses `row["agent_ref"]["name"]` directly to route requests to the correct agent server. The task JSONL files only had `responses_create_params` and `task_data` — no `agent_ref`.

NeMo-Gym has two code paths:
- `run_rollout_collection()` (high-level CLI): has a fallback via `config.agent_name`
- `run_examples()` (low-level API, used by NeMo RL): **no fallback**, requires `agent_ref` in data

## Fix

Added `agent_ref` to every line in both task JSONL files:

```json
{"agent_ref": {"type": "responses_api_agents", "name": "patronus_mcp_simple_agent"}, "responses_create_params": {...}, "task_data": {...}}
```

The agent name `patronus_mcp_simple_agent` comes from the config block name in `patronus_mcp_agent.yaml`.

## How to avoid this in the future

When generating task JSONL files for NeMo-Gym environments used with NeMo RL, always include `agent_ref` matching the agent config block name. The format is:

```json
{"type": "responses_api_agents", "name": "<agent_config_block_name>"}
```

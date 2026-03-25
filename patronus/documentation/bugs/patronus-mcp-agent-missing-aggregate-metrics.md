# PatronusMCPAgent Crashes: Missing aggregate_metrics Method

**Date**: 2026-03-25
**Affected configs**: All `grpo_codebase_exploration*.yaml` configs
**Also present in original source**: `patronus-nemo-gym-integrations/nemo_gym_overlay/responses_api_agents/patronus_mcp_agent/app.py:94`

## Error

```
File ".../responses_api_agents/patronus_mcp_agent/app.py", line 92, in setup_webserver
    app.post("/aggregate_metrics")(self.aggregate_metrics)
AttributeError: 'PatronusMCPAgent' object has no attribute 'aggregate_metrics'
```

The `patronus_mcp_simple_agent` sub-process crashes during FastAPI webserver setup, before it can serve any requests.

## Root cause

`PatronusMCPAgent.setup_webserver()` registers a `/aggregate_metrics` POST endpoint pointing to `self.aggregate_metrics`. However, neither `PatronusMCPAgent` nor any of its parent classes (`SimpleResponsesAPIAgent`, `BaseResponsesAPIAgent`, `BaseServer`) define an `aggregate_metrics` method. Since `PatronusMCPAgent` is a Pydantic model, attribute access for undefined attributes raises `AttributeError` via `__getattr__`.

The `/aggregate_metrics` endpoint is used by NeMo-Gym's dataset viewer and data preparation tools (`nemo_gym/dataset_viewer.py`, `nemo_gym/train_data_utils.py`). It is **not called** during GRPO training rollouts.

This bug also exists in the original `patronus-nemo-gym-integrations` library source.

## Resolution

Removed the `/aggregate_metrics` endpoint registration from `setup_webserver()`. The agent only needs `/v1/responses` and `/run` endpoints for GRPO training.

**Files modified:**
- `patronus/scripts/envs/codebase_exploration/dependencies/responses_api_agents/patronus_mcp_agent/app.py` — removed `app.post("/aggregate_metrics")(self.aggregate_metrics)` from `setup_webserver()`

**Note:** The same bug exists in the upstream `patronus-nemo-gym-integrations` repo at `nemo_gym_overlay/responses_api_agents/patronus_mcp_agent/app.py:94`. The upstream should also be fixed.

**Verified by:** re-running Kubeflow job — `patronus_mcp_simple_agent` webserver starts successfully and serves `/v1/responses` and `/run` endpoints.

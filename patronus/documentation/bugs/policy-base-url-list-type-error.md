# AsyncOpenAI Crashes: policy_base_url is a List, Not a String

**Date**: 2026-03-25
**Affected configs**: All `grpo_codebase_exploration*.yaml` configs

## Error

```
TypeError: Invalid type for url. Expected str or httpx.URL, got <class 'omegaconf.listconfig.ListConfig'>: ['http://10.50.102.27:41333/v1']
```

Every rollout fails — all 16 per step hit this error, so the training loop gets 0 successful rollouts.

## Root cause

`nemo_rl/environments/nemo_gym.py:58` sets `policy_base_url` as `self.cfg["base_urls"]` — a **list** of vLLM endpoint URLs (one per data-parallel instance). Even with a single GPU, it's a 1-element list: `['http://....:PORT/v1']`.

The agent's `app.py` reads this via `global_config_dict.get("policy_base_url", "")` and passes it through as `openai_base_url` to `run_pgym_mcp_env()`. The `patronus-nemo-gym-integrations` entrypoint then passes it to `AsyncOpenAI(base_url=...)`, which calls `httpx.URL(base_url)` — and `httpx.URL` only accepts `str` or `httpx.URL`, not a list.

## Fix

In `app.py`, round-robin across the list of URLs so each agent run targets a single vLLM endpoint, and multi-GPU setups get load distribution:

```python
policy_base_urls = global_config_dict.get("policy_base_url", "")
if isinstance(policy_base_urls, (list, tuple)):
    if self._url_cycle is None:
        self._url_cycle = itertools.cycle([str(u) for u in policy_base_urls])
    policy_base_url = next(self._url_cycle)
else:
    policy_base_url = str(policy_base_urls)
```

With 1 GPU: cycles over a single URL (equivalent to before). With N GPUs: distributes agent runs across all N vLLM instances. All instances have the same refitted weights after each training step, so any instance can serve any request.

## Resolution

**Files modified:**
- `patronus/scripts/envs/codebase_exploration/dependencies/responses_api_agents/patronus_mcp_agent/app.py` — replaced direct `policy_base_url` passthrough with `itertools.cycle`-based round-robin across the URL list; added `import itertools` and `_url_cycle` field on `PatronusMCPAgent`

**Why round-robin instead of just `[0]`:** Taking only the first URL would work for single-GPU but would bottleneck multi-GPU setups by sending all agent requests to one vLLM instance. Round-robin distributes load evenly across all data-parallel vLLM instances. Weight refitting (via IPC/ZMQ for colocated, NCCL broadcast for dedicated) ensures all instances have identical weights, so any instance can serve any request.

**Verified by:** re-running Kubeflow job on single-GPU — `AsyncOpenAI` receives a string URL and rollout collection proceeds.

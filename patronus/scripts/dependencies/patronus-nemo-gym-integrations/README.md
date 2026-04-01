# patronus-nemo-gym-integrations

Integration adapters between Patronus Gym environments and [NeMo-Gym](https://github.com/NVIDIA-NeMo/Gym) for RL training of LLMs. This repository keeps NeMo-side wrappers thin (translation + dispatch) while running environment-specific execution loops externally.

## Supported Environment Types

### Dialog

Two-agent dialog environments where a user agent and an assistant agent converse. The assistant uses domain-specific tools. Three reward types evaluate performance: stop signal, action call correctness, and database state.

The dialog gym core (`gym-dialog-core`) is vendored as a `.whl` package along with its dependencies. The resource server imports it as a library to initialize environments, execute tools, and compute rewards.

### MCP Sandbox

Container-based environments that expose tools via MCP (Model Context Protocol) over stdio. The agent runs inside a Docker container with `setup_task` / agent tools / `run_reward` as MCP endpoints.

Tested images:

- `patronusdevops/nvidia-gym-codebase-exploration`

## Quick Start

The standalone runner (`example.py`) executes Patronus Gym MCP sandbox environments directly, without NeMo-Gym. Useful for local testing and development.

Install:

```bash
make install
```

For MCP sandbox execution, install the MCP extra:

```bash
uv sync --group dev --extra mcp
```

Set your API key and run the example:

```bash
export OPENAI_API_KEY=sk-...

uv run python example.py --runtime docker --tasks coding-example.tasks.jsonl --workers 1
```

Run checks:

```bash
make format
make lint
```

## NeMo-Gym Overlay

The `nemo_gym_overlay/` directory contains ready-to-use NeMo-Gym server code that can be copied directly into a NeMo-Gym checkout.

### Install All Overlays

Copy everything into your NeMo-Gym checkout:

```bash
NEMO_GYM=/path/to/NeMo-Gym
OVERLAY=/path/to/patronus-nemo-gym-integrations/nemo_gym_overlay

cp -r "$OVERLAY/resources_servers/patronus_dialog" "$NEMO_GYM/resources_servers/"
cp -r "$OVERLAY/responses_api_agents/patronus_dialog_agent" "$NEMO_GYM/responses_api_agents/"
cp -r "$OVERLAY/resources_servers/patronus_mcp_agent" "$NEMO_GYM/resources_servers/"
cp -r "$OVERLAY/responses_api_agents/patronus_mcp_agent" "$NEMO_GYM/responses_api_agents/"
```

### Install Dialog Only

```bash
NEMO_GYM=/path/to/NeMo-Gym
OVERLAY=/path/to/patronus-nemo-gym-integrations/nemo_gym_overlay

cp -r "$OVERLAY/resources_servers/patronus_dialog" "$NEMO_GYM/resources_servers/"
cp -r "$OVERLAY/responses_api_agents/patronus_dialog_agent" "$NEMO_GYM/responses_api_agents/"
```

The vendored wheels are referenced in `requirements.txt` and installed automatically by `ng_run` when it creates per-server venvs.

## Dialog Environment

### Configuration

YAML config: `resources_servers/patronus_dialog/configs/patronus_dialog.yaml`

```yaml
patronus_dialog:
  resources_servers:
    patronus_dialog:
      entrypoint: app.py
      domain: agent
      verified: false

patronus_dialog_agent:
  responses_api_agents:
    patronus_dialog_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: patronus_dialog
      model_server:
        type: responses_api_models
        name: policy_model
      user_model_server:
        type: responses_api_models
        name: user_model
      max_turns: 50
      stop_token: "###STOP###"

# User model server. Can point to a different model/endpoint than policy.
user_model:
  responses_api_models:
    openai_model:
      entrypoint: app.py
      openai_base_url: ${policy_base_url}
      openai_api_key: ${policy_api_key}
      openai_model: ${policy_model_name}
```

Model endpoint configuration in `env.yaml` at NeMo-Gym root:

```yaml
policy_base_url: https://api.openai.com/v1
policy_api_key: <your-key>
policy_model_name: gpt-4o

user_base_url: https://api.openai.com/v1
user_api_key: <your-key>
user_model_name: gpt-4o
```

### Running

```bash
cd $NEMO_GYM

# Start servers (requires env.yaml with API key)
ng_run "+config_paths=[resources_servers/patronus_dialog/configs/patronus_dialog.yaml,responses_api_models/openai_model/configs/openai_model.yaml]"

# In another terminal — collect rollouts
ng_collect_rollouts \
  +agent_name=patronus_dialog_agent \
  +input_jsonl_fpath=resources_servers/patronus_dialog/data/example.jsonl \
  +output_jsonl_fpath=results/dialog_rollouts.jsonl \
  "+responses_create_params={max_output_tokens: 16384, temperature: 1.0}"
```

### JSONL Data Format

Each line in the input JSONL:

```json
{
  "responses_create_params": {
    "input": []
  },
  "task_data": {
    "task_id": "...",
    "domain": "car_sales",
    "description": { ... },
    "user": { ... },
    "assistant": { ... },
    "data": { ... },
    "rewards": [ ... ],
    "max_turns": 50
  }
}
```

- **`responses_create_params.input`**: Empty — the resource server provides prompts via `seed_session`.
- **`task_data`**: Full task payload from `combine_tasks.py`. The `domain` field routes to the correct environment class.

Output JSONL contains:

- `reward`: Aggregate score (1.0 if all sub-rewards pass, 0.0 otherwise)
- `reward_avg`: Mean of all sub-reward scores (partial credit)
- `reward_explanation`: Human-readable summary (e.g. `"reward=0.0 - failed, all must pass (stop_signal_check=PASS, action_call_check=FAIL, db_check=PASS)"`)
- `reward_details`: Per-group breakdown (`dialog_rewards`, `assistant_rewards`, `user_rewards`)
- `responses_create_params.input`: Assistant system prompt + first user message
- `responses_create_params.tools`: Tool schemas available to the assistant
- `response.output`: Full conversation from assistant's perspective (messages, tool calls, tool results)
- `dialog_transcript`: Text-only messages exchanged between agents
- `user_agent_trajectory`: Full conversation from user model's perspective (roles flipped)

### Preparing Task Data

Use `combine_tasks.py` from the gym-dialog repo to build task JSON from YAML sources:

```bash
cd /path/to/gym-dialog
./scripts/combine_tasks.py \
  --tasks-dir gym-dialog-tasks/Car-Sales/Deliverables/easy -r \
  --output /tmp/car_sales.tasks.json --skip-errors
```

Then convert to NeMo-Gym JSONL:

```python
import json
tasks = json.load(open("/tmp/car_sales.tasks.json"))
with open("example.jsonl", "w") as f:
    for task in tasks:
        row = {"responses_create_params": {"input": []}, "task_data": task}
        f.write(json.dumps(row) + "\n")
```

## Architecture

### Dialog

```
Agent Server (patronus_dialog_agent/app.py)
  POST /run:
    1. seed_session → Resource Server (prompts + tool schemas)
    2. Create Agent (user) + Agent (assistant) + DialogController
    3. DialogController.run():
         User Agent          DialogController        Assistant Agent
           |                       |                       |
           |-- run(prompt) ------->|                       |
           |<-- user_text ---------|                       |
           |                       |-- run(user_text) ---->|
           |                       |    [model call]       |
           |                       |    [tool loop]        |
           |                       |<-- assistant_text ----|
           |                       |                       |
           |      (repeat until ###STOP### or max_turns)   |
    4. POST /verify → Resource Server (compute rewards)
    5. POST /close → Resource Server (cleanup)
```

Each `Agent` owns its conversation history and handles tool calls internally
(model call -> extract function calls -> POST /tool_call -> feed results back -> repeat).
The `DialogController` only sees final text and relays it between agents.

- **Policy model** (assistant): The training target. Token IDs tracked for RL.
- **User model**: Simulates the customer/guest. Fixed during training.

The resource server manages environment state (databases, tool dispatch) and computes
rewards from three perspectives: dialog-level, assistant-level, and user-level.

### MCP Sandbox

```mermaid
flowchart LR
    A[Agent Server] -- "Ray remote" --> R[run_pgym_mcp_env]
    R -- "result" --> A
    R --> L[Agent loop]
    M[Model Server] --> L
    L -- "MCP stdio" --> C[Container + MCP server]
```

- NeMo agent server stays thin and does not run the full environment loop.
- On `/run`, NeMo agent server dispatches one external runner execution via Ray.
- This package runs the sandbox lifecycle (container + MCP), task setup, tool loop, and reward call.
- Runner output is mapped back into NeMo-Gym response/verify schema by the NeMo-side adapter.

## MCP Sandbox Configuration

YAML config: `resources_servers/patronus_mcp_agent/configs/patronus_mcp_agent.yaml`

```yaml
patronus_mcp_agent_resources_server:
  resources_servers:
    patronus_mcp_agent:
      entrypoint: app.py
      domain: coding
      verified: false
      description: Patronus Gym MCP sandbox environment integration

patronus_mcp_simple_agent:
  responses_api_agents:
    patronus_mcp_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: patronus_mcp_agent_resources_server
      model_server:
        type: responses_api_models
        name: policy_model
      datasets:
      - name: example
        type: example
        jsonl_fpath: resources_servers/patronus_mcp_agent/data/example.jsonl
      docker_image: patronusdevops/nvidia-gym-codebase-exploration:2026-02-25.1
      container_entrypoint_args:
      - uv
      - run
      - --project
      - /patronus-gym/envs/gym-codebase-exploration
      - python
      - -m
      - gym_codebase_exploration.mcp_server
      env_passthrough:
      - OPENAI_API_KEY
      max_turns: 80
      concurrency: 5
```

### Running MCP Sandbox

```bash
cd $NEMO_GYM

ng_run "+config_paths=[resources_servers/patronus_mcp_agent/configs/patronus_mcp_agent.yaml,responses_api_models/openai_model/configs/openai_model.yaml]"

ng_collect_rollouts \
  +agent_name=patronus_mcp_simple_agent \
  +input_jsonl_fpath=resources_servers/patronus_mcp_agent/data/example.jsonl \
  +output_jsonl_fpath=results/patronus_rollouts.jsonl \
  +num_repeats=1 \
  "+responses_create_params={max_output_tokens: 16384, temperature: 1.0}"
```

## Development

### Vendoring (Rebuilding Wheels)

To rebuild the vendored dialog wheels after changes to gym-dialog or patronus-gym:

```bash
# 1. Vendor pgym into gym-dialog first
cd /path/to/gym-dialog
make vendor

# 2. Build and vendor into overlay (and NeMo-Gym dev copy if present)
cd /path/to/patronus-nemo-gym-integrations
./scripts/vendor_gym_dialog.sh /path/to/gym-dialog
```

The script builds `gym-dialog-core`, copies it + `patronus-gym-rewards` to the overlay vendor directory, and updates `requirements.txt` with the correct wheel filenames. No version strings are hardcoded.

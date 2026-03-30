# Patronus MCP Agent

NeMo-Gym agent integration for Patronus Gym MCP sandbox environments.

This agent dispatches the full episode to the external `patronus-nemo-gym-integrations` library via Ray, which handles:

1. Container lifecycle (Docker-based MCP sandbox)
2. MCP tool calling (setup_task, agent tools, run_reward)
3. OpenAI Responses API agent loop
4. Reward evaluation

## Config

Main config: `resources_servers/patronus_mcp_agent/configs/patronus_mcp_agent.yaml`

Key fields:

- `docker_image`: Docker image for the MCP sandbox environment
- `container_entrypoint_args`: Command executed inside the container to start the MCP server
- `env_passthrough`: Environment variable names forwarded to the container (e.g., API keys)
- `max_turns`: Maximum model-tool loop iterations
- `concurrency`: Maximum concurrent /run tasks

## Usage

```bash
# Start servers
ng_run "+config_paths=[resources_servers/patronus_mcp_agent/configs/patronus_mcp_agent.yaml,responses_api_models/openai_model/configs/openai_model.yaml]"

# Collect rollouts
ng_collect_rollouts \
  +agent_name=patronus_mcp_simple_agent \
  +input_jsonl_fpath=resources_servers/patronus_mcp_agent/data/example.jsonl \
  +output_jsonl_fpath=results/patronus_rollouts.jsonl \
  +num_repeats=1
```

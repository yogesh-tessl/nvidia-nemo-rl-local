# Description

This is a dummy resource server for the Patronus MCP agent integration. The agent dispatches the full episode to the external `patronus-nemo-gym-integrations` library via Ray, which handles container lifecycle, MCP tool calling, and reward evaluation. This resource server satisfies NeMo-Gym framework requirements but its `verify()` endpoint is never called during normal operation.

See `responses_api_agents/patronus_mcp_agent/` for the agent implementation.

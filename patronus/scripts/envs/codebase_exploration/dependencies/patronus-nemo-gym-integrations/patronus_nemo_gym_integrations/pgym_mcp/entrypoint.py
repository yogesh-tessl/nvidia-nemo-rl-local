"""Entrypoints for PGym MCP integration."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict

from openai import AsyncOpenAI

from .http_client import create_oai_client
from .mcp_sandbox import PGymMCPConnection, PGymMCPSandbox
from .openai_agent import Agent
from .runtimes import Runtime, get_runtime

logger = logging.getLogger(__name__)


class AgentConfig(TypedDict, total=False):
    model: str
    completion_params: dict[str, Any]
    max_turns: int
    openai_base_url: str
    debug_dir: str
    debug_persist: Literal["none", "latest", "all"]
    debug_prefix: str


async def run_pgym_mcp_env(
    *,
    task_data: dict[str, Any],
    task_config: dict[str, Any] | None = None,
    runtime: Runtime,
    image: str,
    cmd: list[str],
    env_passthrough: list[str] | None = None,
    agent_config: AgentConfig | None = None,
) -> dict[str, Any]:
    """Run one PGym MCP environment episode.

    Args:
        task_data: Task payload passed to the environment via ``setup_task``.
        task_config: Environment-specific setup configuration forwarded to
            ``setup_task``.
        runtime: Container runtime strategy name used to launch the MCP server.
        image: Runtime-specific image reference (for example a Docker image tag
            or a Singularity/Apptainer image URI/path).
        cmd: Command executed inside the image to start the MCP server process.
        env_passthrough: Environment variable names forwarded from host to
            runtime process.
        agent_config: Model/agent execution configuration (model name, turns,
            debug options).

    Returns:
        Runner result payload containing model output, history, and reward data.
    """
    cfg: AgentConfig = agent_config or {}
    resolved_debug_dir = Path(cfg["debug_dir"]) if "debug_dir" in cfg else None
    resolved_debug_prefix = cfg.get(
        "debug_prefix", f"pgym_agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    client = create_oai_client(
        base_url=cfg.get("openai_base_url"),
        debug_dir=resolved_debug_dir,
        prefix=resolved_debug_prefix,
        persist=cfg.get("debug_persist", "latest"),
    )

    async with client:
        async with PGymMCPSandbox(
            runtime=get_runtime(runtime),
            image=image,
            cmd=cmd,
            env_passthrough=env_passthrough or [],
        ) as sandbox:
            return await run_agent(
                client=client,
                sandbox=sandbox,
                task_data=task_data,
                task_config=task_config,
                agent_config=cfg,
            )


async def run_agent(
    *,
    client: AsyncOpenAI,
    sandbox: PGymMCPConnection,
    task_data: dict[str, Any],
    task_config: dict[str, Any] | None = None,
    agent_config: AgentConfig | None = None,
) -> dict[str, Any]:
    """Run PGym setup -> Responses agent -> external reward flow."""
    cfg = task_config or {}
    agent_cfg: AgentConfig = agent_config or {}
    setup_obj = await sandbox.setup_task(task=task_data, config=cfg)
    logger.debug("setup_task response: %s", setup_obj.model_dump(mode="json"))

    toolset = sandbox.agent_tools(available_tools=setup_obj.available_tools)
    logger.info("agent tools: %s", [tool.name for tool in toolset.tools])

    agent = Agent(
        system_prompt=setup_obj.system_prompt,
        developer_prompt=setup_obj.developer_prompt,
        user_prompt=setup_obj.user_prompt,
        client=client,
        model=agent_cfg.get("model", "gpt-4.1-mini"),
        tools=list(toolset.tools),
        completion_params=agent_cfg.get("completion_params"),
        max_turns=agent_cfg.get("max_turns", 50),
    )
    final_text = await agent.run()

    reward = await sandbox.run_reward(
        history=agent.history.pgym_history,
        turn=agent.turn,
        final_turn=True,
    )

    return {
        "status": "ok",
        "mode": "responses_agent",
        "setup": setup_obj.model_dump(mode="json"),
        "tools": [tool.name for tool in toolset.tools],
        "turn": agent.turn,
        "final_text": final_text,
        "history": agent.history.oai_messages,
        "reward": None if reward is None else reward.score,
        "reward_raw": None if reward is None else reward.model_dump(mode="json"),
    }

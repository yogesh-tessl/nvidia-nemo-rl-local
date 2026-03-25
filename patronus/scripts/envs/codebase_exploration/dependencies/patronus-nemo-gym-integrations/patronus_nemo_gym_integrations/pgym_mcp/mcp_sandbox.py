"""MCP sandbox lifecycle and connection API for PGym environments."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import timedelta
from os import environ
from typing import Any, TypeVar

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
from pydantic import BaseModel, ValidationError

from .models import PGymHistory, PGymReward, PGymSetupObject
from .runtimes import MCPRuntime, RuntimeLaunch

META_TOOL_NAMES = {"setup_task", "run_reward"}
logger = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True)
class PGymTool:
    name: str
    description: str | None
    input_schema: dict[str, Any]
    callable: Callable[..., Awaitable[Any]]


@dataclass
class PGymToolset:
    tools: Sequence[PGymTool]

    def __post_init__(self) -> None:
        self._tools_map = {tool.name: tool for tool in self.tools}

    def get(self, name: str) -> PGymTool:
        tool = self._tools_map.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: {name}")
        return tool

    def filter(self, include: list[str] | None = None) -> PGymToolset:
        if include is None:
            return PGymToolset(list(self.tools))

        allowed = set(include)
        return PGymToolset([tool for tool in self.tools if tool.name in allowed])

    def as_responses_api_def(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            }
            for tool in self.tools
        ]


class PGymMCPConnection:
    def __init__(self, *, session: Any, tools: Sequence[dict[str, Any]]):
        self._session = session
        self._tools = PGymToolset(
            [
                PGymTool(
                    name=tool["name"],
                    description=tool.get("description"),
                    input_schema=tool["input_schema"],
                    callable=self._build_tool_callable(tool["name"]),
                )
                for tool in tools
            ]
        )

    def _build_tool_callable(self, name: str) -> Callable[..., Awaitable[Any]]:
        async def _call(**kwargs: Any) -> Any:
            return await self.call_agent_tool(name=name, args=dict(kwargs))

        return _call

    async def setup_task(self, *, task: dict[str, Any], config: dict[str, Any]) -> PGymSetupObject:
        resp = await self._call_tool_directly(
            "setup_task",
            args={
                "task": task,
                "config": config,
                "kwargs": {},
            },
        )

        setup_obj = self._parse_meta_tool_response(
            tool_name="setup_task",
            raw=resp,
            model_type=PGymSetupObject,
            allow_none=False,
        )
        if setup_obj is None:
            raise RuntimeError("setup_task returned null; environment contract violated")
        logger.info("setup_task available_tools=%s", setup_obj.available_tools)
        return setup_obj

    async def run_reward(
        self, *, history: PGymHistory, turn: int, final_turn: bool
    ) -> PGymReward | None:
        resp = await self._call_tool_directly(
            "run_reward",
            args={
                "history": history.model_dump(mode="json"),
                "turn": turn,
                "final_turn": final_turn,
                "kwargs": {},
            },
        )

        return self._parse_meta_tool_response(
            tool_name="run_reward",
            raw=resp,
            model_type=PGymReward,
            allow_none=True,
        )

    def agent_tools(self, *, available_tools: list[str] | None = None) -> PGymToolset:
        return self._tools.filter(include=available_tools)

    async def call_agent_tool(self, *, name: str, args: dict[str, Any] | None = None) -> Any:
        if name in META_TOOL_NAMES:
            raise ValueError(f"Meta tool '{name}' cannot be called through call_agent_tool.")

        self._tools.get(name)
        return await self._call_tool_directly(name, args=args or {})

    async def _call_tool_directly(self, name: str, args: dict[str, Any] | None = None) -> Any:
        result = await self._session.call_tool(name, args or {})
        logger.debug("raw tool result for '%s': %s", name, result.model_dump(mode="json"))

        if result.isError:
            texts = [getattr(c, "text", None) for c in result.content]
            text_values = [t for t in texts if isinstance(t, str)]
            error_msg = "\n".join(text_values) if text_values else f"Tool call failed: {name}"
            raise RuntimeError(error_msg)

        structured_content = getattr(result, "structuredContent", None)
        if structured_content is not None:
            if isinstance(structured_content, dict) and "result" in structured_content:
                return structured_content["result"]
            return structured_content

        texts = [getattr(c, "text", None) for c in result.content]
        text_values = [t for t in texts if isinstance(t, str)]
        if text_values:
            merged = "\n".join(text_values)
            try:
                return json.loads(merged)
            except json.JSONDecodeError:
                return merged

        return [c.model_dump(mode="json") for c in result.content]

    def _parse_meta_tool_response(
        self,
        *,
        tool_name: str,
        raw: Any,
        model_type: type[TModel],
        allow_none: bool,
    ) -> TModel | None:
        if raw is None:
            if allow_none:
                return None
            raise RuntimeError(f"{tool_name} returned null; environment contract violated")

        payload: Any
        if isinstance(raw, dict):
            payload = raw
        elif isinstance(raw, str):
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                raise TypeError(
                    f"{tool_name} returned string output that is not valid JSON."
                ) from None
        else:
            type_name = type(raw).__name__
            raise TypeError(
                f"{tool_name} returned unsupported type {type_name}; expected str or dict."
            )

        if not isinstance(payload, dict):
            payload_type = type(payload).__name__
            raise TypeError(f"{tool_name} must resolve to a JSON object; got {payload_type}.")

        try:
            return model_type.model_validate(payload)
        except ValidationError as exc:
            raise TypeError(
                f"{tool_name} response failed {model_type.__name__} validation: {exc}"
            ) from exc


class PGymMCPSandbox:
    def __init__(
        self,
        *,
        runtime: MCPRuntime,
        image: str,
        cmd: Sequence[str],
        env_passthrough: Sequence[str] = (),
        timeout: float = 30,
        read_timeout: float = 300,
    ):
        self.runtime = runtime
        self.image = image
        self.cmd = list(cmd)
        self.env_passthrough = list(env_passthrough)
        self.timeout = timeout
        self.read_timeout = read_timeout

        self._session: Any = None
        self._stack_cm: AsyncExitStack | None = None
        self._launch: RuntimeLaunch | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> PGymMCPConnection:
        async with self._lock:
            if self._session is not None:
                raise RuntimeError("Sandbox session already started.")
            if not self.cmd:
                raise ValueError("cmd must be a non-empty sequence")
            if not self.image:
                raise ValueError("image must be a non-empty string")

            launch = self.runtime.build_launch(
                image=self.image,
                cmd=self.cmd,
                env_passthrough=self.env_passthrough,
                env_values={k: environ[k] for k in self.env_passthrough if k in environ},
            )
            logger.info("starting MCP server: %s", " ".join(launch.redacted_cmd))

            server_params = StdioServerParameters(
                command=launch.command,
                args=launch.args,
                env=self._build_process_env(launch.extra_env),
            )

            stack = AsyncExitStack()
            read_stream, write_stream = await stack.enter_async_context(stdio_client(server_params))
            session = await stack.enter_async_context(
                ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=timedelta(seconds=self.read_timeout),
                )
            )

            await asyncio.wait_for(session.initialize(), timeout=self.timeout)

            result = await session.list_tools()
            tool_names = [tool.name for tool in result.tools]
            logger.info("discovered tools: %s", tool_names)

            missing = [name for name in META_TOOL_NAMES if name not in tool_names]
            if missing:
                await stack.aclose()
                raise RuntimeError(f"Missing required MCP meta tools: {missing}")

            all_tools = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.inputSchema,
                }
                for t in result.tools
                if t.name not in META_TOOL_NAMES
            ]

            logger.info("agent-callable tools: %s", [t["name"] for t in all_tools])

            self._stack_cm = stack
            self._session = session
            self._launch = launch
            return PGymMCPConnection(session=session, tools=all_tools)

    async def __aexit__(self, exc_type, exc, tb) -> None:
        async with self._lock:
            try:
                if self._stack_cm is not None:
                    await self._stack_cm.aclose()
                    self._stack_cm = None
                self._session = None
                logger.info("MCP session closed")
            finally:
                if self._launch is not None:
                    await self.runtime.cleanup(self._launch)
                self._launch = None

    def _build_process_env(self, extra: dict[str, str]) -> dict[str, str]:
        env = get_default_environment()
        env.update(extra)
        return env

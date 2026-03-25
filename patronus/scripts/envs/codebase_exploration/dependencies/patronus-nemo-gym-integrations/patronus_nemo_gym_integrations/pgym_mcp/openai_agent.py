"""OpenAI Responses-based PGym agent loop."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from openai import AsyncOpenAI
from openai.types.responses import Response, ResponseFunctionToolCall, ResponseInputItemParam
from openai.types.responses.function_tool_param import FunctionToolParam
from openai.types.responses.tool_param import ToolParam

from .mcp_sandbox import PGymTool
from .models import (
    AssistantTextPart,
    PGymHistory,
    RequestMessage,
    ResponseMessage,
    SystemPromptPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

logger = logging.getLogger(__name__)


@dataclass
class AgentHistory:
    pgym_history: PGymHistory = field(default_factory=lambda: PGymHistory(messages=[]))
    oai_messages: list[ResponseInputItemParam] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        *,
        system_prompt: str | None,
        developer_prompt: str | None,
        user_prompt: str | None,
        client: AsyncOpenAI,
        model: str,
        tools: Sequence[PGymTool],
        completion_params: Mapping[str, Any] | None = None,
        max_turns: int = 50,
        history: AgentHistory | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._tools = list(tools)
        self._tool_map = {tool.name: tool for tool in self._tools}
        self._completion_params = dict(completion_params or {})
        self._history = history or AgentHistory()
        self._turn = 0
        self._pending_tool_calls: list[ResponseFunctionToolCall] = []
        self._max_turns = max_turns

        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if len(self._tool_map) != len(self._tools):
            raise ValueError("Tool names must be unique.")

        for reserved_key in ("input", "model", "tools", "stream"):
            self._completion_params.pop(reserved_key, None)

        function_tools = [
            cast(
                FunctionToolParam,
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": cast(dict[str, object], tool.input_schema),
                },
            )
            for tool in self._tools
        ]
        self._responses_tools: list[ToolParam] = cast(list[ToolParam], function_tools)

        self._append_prompt(role="system", content=system_prompt)
        self._append_prompt(role="developer", content=developer_prompt)
        self._append_prompt(role="user", content=user_prompt)

    @property
    def history(self) -> AgentHistory:
        return self._history

    @property
    def turn(self) -> int:
        return self._turn

    async def run(self) -> str:
        last_text = ""
        while True:
            if self._turn >= self._max_turns:
                raise RuntimeError(f"Reached max turns ({self._max_turns}) before final response.")
            last_text = await self.next()
            if not self._pending_tool_calls:
                return last_text

    async def next(self) -> str:
        if self._pending_tool_calls:
            await self._execute_pending_tool_calls()
            self._pending_tool_calls = []

        logger.info("turn=%d sending responses request", self._turn + 1)
        response = await self._client.responses.create(
            model=self._model,
            input=self._history.oai_messages,
            tools=self._responses_tools,
            **self._completion_params,
        )

        self._turn += 1
        text = self._append_response_to_histories(response)
        self._pending_tool_calls = [
            item for item in response.output if isinstance(item, ResponseFunctionToolCall)
        ]
        logger.info(
            "turn=%d responses received items=%d tool_calls=%d",
            self._turn,
            len(response.output),
            len(self._pending_tool_calls),
        )
        return text

    def _append_prompt(self, *, role: str, content: str | None) -> None:
        if not content:
            return

        self._history.oai_messages.append(
            cast(
                ResponseInputItemParam,
                {
                    "type": "message",
                    "role": role,
                    "content": [{"type": "input_text", "text": content}],
                },
            )
        )

        if role in {"system", "developer"}:
            self._history.pgym_history.messages.append(
                RequestMessage(
                    kind="request",
                    parts=[
                        SystemPromptPart(
                            part_kind="system-prompt",
                            content=content if role == "system" else f"[developer]\n{content}",
                        )
                    ],
                )
            )
            return

        if role == "user":
            self._history.pgym_history.messages.append(
                RequestMessage(
                    kind="request",
                    parts=[UserPromptPart(part_kind="user-prompt", content=content)],
                )
            )

    async def _execute_pending_tool_calls(self) -> None:
        for tool_call in self._pending_tool_calls:
            tool = self._tool_map.get(tool_call.name)
            if tool is None:
                raise RuntimeError(f"Unknown tool requested by model: {tool_call.name}")

            args = self._parse_tool_args(tool_call)
            result = await tool.callable(**args)
            output = self._serialize_tool_output(result, tool_name=tool_call.name)

            self._history.oai_messages.append(
                cast(
                    ResponseInputItemParam,
                    {
                        "type": "function_call_output",
                        "call_id": tool_call.call_id,
                        "output": output,
                    },
                )
            )
            self._history.pgym_history.messages.append(
                RequestMessage(
                    kind="request",
                    parts=[
                        ToolReturnPart(
                            part_kind="tool-return",
                            tool_name=tool_call.name,
                            tool_call_id=tool_call.call_id,
                            content=output,
                        )
                    ],
                )
            )

    def _append_response_to_histories(self, response: Response) -> str:
        response_parts: list[ThinkingPart | ToolCallPart | AssistantTextPart] = []
        text_fragments: list[str] = []

        for item in response.output:
            self._history.oai_messages.append(
                cast(ResponseInputItemParam, item.model_dump(mode="json"))
            )

            if item.type == "reasoning":
                summary_text = "\n".join(summary.text for summary in item.summary if summary.text)
                if summary_text:
                    response_parts.append(ThinkingPart(part_kind="thinking", content=summary_text))
                continue

            if item.type == "function_call":
                response_parts.append(
                    ToolCallPart(
                        part_kind="tool-call",
                        tool_name=item.name,
                        args=self._parse_tool_args(item),
                        tool_call_id=item.call_id,
                    )
                )
                continue

            if item.type != "message":
                continue

            for content_item in item.content:
                if content_item.type == "output_text":
                    response_parts.append(
                        AssistantTextPart(part_kind="text", content=content_item.text)
                    )
                    text_fragments.append(content_item.text)
                elif content_item.type == "refusal":
                    response_parts.append(
                        AssistantTextPart(part_kind="text", content=content_item.refusal)
                    )
                    text_fragments.append(content_item.refusal)

        if response_parts:
            self._history.pgym_history.messages.append(
                ResponseMessage(kind="response", parts=response_parts)
            )

        return "\n".join(fragment for fragment in text_fragments if fragment)

    def _parse_tool_args(self, tool_call: ResponseFunctionToolCall) -> dict[str, Any]:
        try:
            payload = json.loads(tool_call.arguments) if tool_call.arguments else {}
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Tool '{tool_call.name}' received invalid JSON arguments: {tool_call.arguments}"
            ) from exc

        if not isinstance(payload, dict):
            raise RuntimeError(f"Tool '{tool_call.name}' arguments must decode to an object.")
        return payload

    def _serialize_tool_output(self, output: Any, *, tool_name: str) -> str:
        if isinstance(output, str):
            return output
        if isinstance(output, dict):
            return json.dumps(output)
        if output is None:
            return "Tool returned no output."
        type_name = type(output).__name__
        raise TypeError(
            f"Tool '{tool_name}' returned unsupported output type {type_name}; "
            "expected str, dict, or None."
        )

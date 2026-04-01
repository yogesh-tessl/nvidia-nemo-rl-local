"""Agent abstractions for the Patronus Dialog environment.

Provides stateful agent wrappers around NeMo-Gym model servers and a
DialogController that orchestrates the dual-control turn loop.

Design:
- Each Agent owns its conversation history from its own perspective.
- The DialogController composes a user agent and an assistant agent,
  alternating turns and managing the shared dialog transcript.
- Model responses are parsed into NeMoGymResponse objects (not raw dicts).
- Output items from one call can be fed directly as input to the next
  (same pattern as aviary simple_agent).
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, TypeVar, overload

from openai.types.responses import ToolParam
from pydantic import BaseModel

from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputItem,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.server_utils import ServerClient, get_response_json, raise_for_status


logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class _ToolResponse(BaseModel):
    """Mirrors the resource server's PatronusDialogToolResponse."""

    result: str


# ---------------------------------------------------------------------------
# ServerHandle
# ---------------------------------------------------------------------------


class ServerHandle:
    """Thin wrapper for stateful HTTP communication with a NeMo-Gym server.

    Encapsulates a ServerClient + server name + cookies so callers don't
    have to juggle cookie propagation manually.  Supports optional
    serialization/deserialization of request and response bodies.
    """

    def __init__(
        self,
        server_client: ServerClient,
        server_name: str,
        cookies: Any = None,
    ) -> None:
        self.server_client = server_client
        self.server_name = server_name
        self.cookies = cookies

    @overload
    async def post(self, url_path: str, data: dict | BaseModel | None = ...) -> dict: ...
    @overload
    async def post(self, url_path: str, data: dict | BaseModel | None = ..., *, response_cls: type[T]) -> T: ...

    async def post(
        self,
        url_path: str,
        data: dict | BaseModel | None = None,
        *,
        response_cls: type[T] | None = None,
    ) -> dict | T:
        """POST to the server, auto-managing cookies.

        Args:
            url_path: The endpoint path (e.g. "/seed_session", "/v1/responses").
            data: Request body. BaseModel is serialized via model_dump(),
                  dict is passed as-is, None sends {}.
            response_cls: If provided, the response JSON is deserialized
                          into this BaseModel subclass via model_validate().
                          Otherwise returns a raw dict.

        Returns:
            Parsed response — either a BaseModel instance or a dict.
        """
        json_data = data if data is not None else {}

        response = await self.server_client.post(
            server_name=self.server_name,
            url_path=url_path,
            json=json_data,
            cookies=self.cookies,
        )
        await raise_for_status(response)
        if response.cookies:
            self.cookies = {**(self.cookies or {}), **response.cookies}
        response_json = await get_response_json(response)

        if response_cls is not None:
            return response_cls.model_validate(response_json)
        return response_json


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_text(response: NeMoGymResponse) -> str:
    """Extract text content from the last assistant message in a response."""
    for item in reversed(response.output):
        if isinstance(item, NeMoGymResponseOutputMessage) and item.role == "assistant":
            for part in item.content:
                if isinstance(part, NeMoGymResponseOutputText):
                    return part.text
    return ""


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """Minimal interface for agents in the dialog environment."""

    @abstractmethod
    async def run(self, user_prompt: str | None = None) -> str:
        """Run the agent and return its text response.

        Args:
            user_prompt: Optional message to inject before generating a response.

        Returns:
            The agent's text output.
        """
        ...


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class Agent(BaseAgent):
    """Stateful wrapper around a NeMo-Gym model server.

    Tracks conversation history from the agent's own perspective.
    Each call to run() loops: call model, execute any tool calls via
    the resource server, feed results back, repeat — until the model
    produces a final text message (no tool calls).

    Used for both the assistant (policy) and user agents.  The user
    agent typically has no tools and no resource server handle.
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        model: ServerHandle,
        resources: ServerHandle,
        tool_schemas: list[ToolParam],
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.resources = resources
        self.tool_schemas = tool_schemas
        self.sampling_params = sampling_params or {}
        self._history: list[NeMoGymResponseOutputItem] = [
            NeMoGymEasyInputMessage(role="developer", content=system_prompt),
        ]

    @property
    def history(self) -> list[NeMoGymResponseOutputItem]:
        """Read-only view of the agent's conversation history."""
        return list(self._history)

    async def run(self, user_prompt: str | None = None) -> str:
        """Call the model server and handle tool calls until a final text response.

        If user_prompt is provided, it is appended to history before calling.
        Model output items are appended to history automatically.
        Tool calls are executed against the resource server and results
        are fed back to the model in a loop.

        Returns the final text content from the model.
        """
        if user_prompt is not None:
            self._history.append(NeMoGymEasyInputMessage(role="user", content=user_prompt))

        while True:
            body = NeMoGymResponseCreateParamsNonStreaming(
                input=self._history,
                tools=self.tool_schemas,
                **self.sampling_params,
            )
            response = await self.model.post("/v1/responses", body, response_cls=NeMoGymResponse)

            self._history.extend(response.output)

            fn_calls = [o for o in response.output if isinstance(o, NeMoGymResponseFunctionToolCall)]
            if not fn_calls:
                return _extract_text(response)

            for fc in fn_calls:
                result = await self._call_tool(fc)
                self._history.append(result)

    async def _call_tool(self, tool_call: NeMoGymResponseFunctionToolCall) -> NeMoGymFunctionCallOutput:
        """Execute a tool call against the resource server.

        Args:
            tool_call: The function call item from the model response.

        Returns:
            A NeMoGymFunctionCallOutput to append to history.
        """
        arguments = json.loads(tool_call.arguments) if isinstance(tool_call.arguments, str) else tool_call.arguments
        result = await self.resources.post(
            "/tool_call",
            {"tool_name": tool_call.name, "arguments": arguments},
            response_cls=_ToolResponse,
        )
        return NeMoGymFunctionCallOutput(
            call_id=tool_call.call_id,
            output=result.result,
            type="function_call_output",
            status="completed",
        )


# ---------------------------------------------------------------------------
# DialogController
# ---------------------------------------------------------------------------


class DialogController(BaseAgent):
    """Orchestrates the dual-control dialog between a user agent and an assistant agent.

    Responsibilities:
    - Run the turn loop (user speaks, assistant responds, repeat)
    - Track the public dialog history (text messages exchanged between agents)
    - Build the three reward histories (dialog, assistant, user perspectives)

    Tool calls are handled internally by each Agent — the controller only
    sees final text messages and relays them between agents.
    """

    history: list[NeMoGymResponseOutputItem]

    def __init__(
        self,
        *,
        user: Agent,
        assistant: Agent,
        max_turns: int = 50,
        stop_token: str = "###STOP###",
    ) -> None:
        self.user = user
        self.assistant = assistant
        self.max_turns = max_turns
        self.stop_token = stop_token
        self.history: list[NeMoGymResponseOutputItem] = []

    async def run(self, user_prompt: str | None = None) -> str:
        """Execute the full dialog loop.

        User always speaks first. Alternates user/assistant turns
        until stop_token or max_turns is reached.

        Returns the assistant's final text message.
        """
        user_text = await self._run_user_turn(user_prompt)

        if self._has_stop_token(user_text):
            logger.info("Stop token found in first user message")
            return ""

        assistant_text = ""
        for turn in range(self.max_turns):
            assistant_text = await self._run_assistant_turn(user_text)
            if self._has_stop_token(assistant_text):
                logger.info(f"Stop token in assistant response at turn {turn}")
                break

            user_text = await self._run_user_turn(assistant_text)
            if self._has_stop_token(user_text):
                logger.info(f"Stop token in user response at turn {turn}")
                break
        else:
            logger.info(f"Max turns ({self.max_turns}) reached")

        return assistant_text

    async def _run_user_turn(self, user_prompt: str | None = None) -> str:
        """Execute one user turn and record in history."""
        user_text = await self.user.run(user_prompt)
        self.history.append(NeMoGymEasyInputMessage(role="user", content=user_text))
        return user_text

    async def _run_assistant_turn(self, user_text: str) -> str:
        """Execute one assistant turn and record in history.

        user_text is passed as the user_prompt to the assistant's run().
        """
        assistant_text = await self.assistant.run(user_text)
        self.history.append(NeMoGymEasyInputMessage(role="assistant", content=assistant_text))
        return assistant_text

    def _has_stop_token(self, text: str | None) -> bool:
        """Check if text contains the stop token."""
        return self.stop_token in (text or "")

"""Patronus Dialog Gym resource server for NeMo-Gym.

Wraps gym-dialog-core environments as a NeMo-Gym resource server with:
- /seed_session: Initialize environment from task data, return prompts + tools
- /tool_call: Execute environment tools
- /verify: Run reward functions and return aggregated scalar reward
"""

import inspect
import json
import logging
from collections.abc import Callable
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from fastapi import FastAPI, Request
from gym_dialog.registry import ENVIRONMENT_CLASSES
from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    SimpleResourcesServer,
)
from openai.types.responses import FunctionToolParam
from patronus_gym.rewards import History
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool schema conversion (callable -> OpenAI FunctionToolParam)
# ---------------------------------------------------------------------------

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
    type(None): "null",
}


def _python_type_to_json_schema(py_type: Any) -> dict[str, Any]:
    """Convert a Python type annotation to JSON Schema."""
    origin = get_origin(py_type)

    # Union (including X | None)
    if origin is Union:
        args = get_args(py_type)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_json_schema(non_none[0])
        # Multi-type union: fall back to string
        return {"type": "string"}

    # Literal["a", "b"]
    if origin is Literal:
        values = get_args(py_type)
        if values and isinstance(values[0], str):
            return {"type": "string", "enum": list(values)}
        if values and isinstance(values[0], int):
            return {"type": "integer", "enum": list(values)}
        return {"enum": list(values)}

    # list[X]
    if origin is list:
        args = get_args(py_type)
        if args:
            return {"type": "array", "items": _python_type_to_json_schema(args[0])}
        return {"type": "array"}

    # dict
    if origin is dict:
        return {"type": "object"}

    # Basic types
    if py_type in _TYPE_MAP:
        return {"type": _TYPE_MAP[py_type]}

    return {"type": "string"}


def _parse_docstring_args(docstring: str) -> dict[str, str]:
    """Extract parameter descriptions from Google-style Args: section."""
    descriptions: dict[str, str] = {}
    lines = docstring.split("\n")
    in_args = False
    current_param = None
    current_desc_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Args:"):
            in_args = True
            continue
        if not in_args:
            continue
        if stripped.startswith(("Returns:", "Raises:", "Note:", "Example:")):
            break
        if not stripped:
            continue

        if ":" in stripped and not stripped.startswith(" "):
            if current_param:
                descriptions[current_param] = " ".join(current_desc_lines).strip()

            colon_idx = stripped.index(":")
            param_part = stripped[:colon_idx].strip()
            if "(" in param_part:
                param_part = param_part[: param_part.index("(")].strip()
            current_param = param_part
            current_desc_lines = [stripped[colon_idx + 1 :].strip()]
        elif current_param:
            current_desc_lines.append(stripped)

    if current_param:
        descriptions[current_param] = " ".join(current_desc_lines).strip()

    return descriptions


def callable_to_tool_schema(func: Callable[..., Any]) -> dict[str, Any]:
    """Convert a Python callable to an OpenAI FunctionToolParam dict."""
    name = getattr(func, "__name__", "unknown")

    docstring = inspect.getdoc(func) or ""
    description = docstring.split("\n")[0].strip() if docstring else name

    arg_descriptions = _parse_docstring_args(docstring) if docstring else {}

    sig = inspect.signature(func)
    hints = get_type_hints(func) if hasattr(func, "__annotations__") else {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name == "self":
            continue

        param_type = hints.get(param_name, str)
        schema = _python_type_to_json_schema(param_type)

        if param_name in arg_descriptions:
            schema["description"] = arg_descriptions[param_name]

        properties[param_name] = schema

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        parameters["required"] = required

    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": parameters,
        "strict": False,
    }


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class PatronusDialogResourcesServerConfig(BaseResourcesServerConfig):
    pass


class PatronusDialogSeedSessionRequest(BaseSeedSessionRequest):
    task_data: dict[str, Any]


class PatronusDialogSeedSessionResponse(BaseSeedSessionResponse):
    assistant_agent_system_prompt: str
    user_agent_system_prompt: str
    user_agent_user_prompt: str
    tool_schemas: list[FunctionToolParam]
    max_turns: int


class PatronusDialogVerifyRequest(BaseModel):
    """Custom verify request with pre-built histories for each reward group."""

    dialog_history: list[dict[str, Any]]
    assistant_history: list[dict[str, Any]]
    user_history: list[dict[str, Any]]


class PatronusDialogVerifyResponse(BaseModel):
    reward: float
    reward_details: dict[str, Any] = Field(default_factory=dict)


class PatronusDialogToolRequest(BaseModel):
    tool_name: str
    arguments: dict


class PatronusDialogToolResponse(BaseModel):
    result: str


# ---------------------------------------------------------------------------
# NeMo-Gym messages -> pydantic_ai History conversion
# ---------------------------------------------------------------------------


def _messages_to_history(messages: list[dict[str, Any]]) -> History:
    """Convert a list of message dicts to a pydantic_ai History.

    Each dict has 'role' and 'content'. Messages with role 'assistant' become
    ModelResponse, all others become ModelRequest. Tool calls/results are
    represented as function_call/function_call_output types.
    """
    pyd_messages = []
    for msg in messages:
        msg_type = msg.get("type", "message")
        role = msg.get("role", "")
        content = msg.get("content", "")

        if msg_type == "function_call":
            tool_name = msg.get("name", "")
            arguments = msg.get("arguments", "{}")
            call_id = msg.get("call_id", "")
            try:
                args_dict = (
                    json.loads(arguments) if isinstance(arguments, str) else arguments
                )
            except json.JSONDecodeError:
                args_dict = arguments
            pyd_messages.append(
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=tool_name, args=args_dict, tool_call_id=call_id
                        )
                    ]
                )
            )
        elif msg_type == "function_call_output":
            call_id = msg.get("call_id", "")
            output = msg.get("output", "")
            pyd_messages.append(
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="", content=output, tool_call_id=call_id
                        )
                    ]
                )
            )
        elif role == "assistant":
            pyd_messages.append(ModelResponse(parts=[TextPart(content=content)]))
        elif role in ("system", "developer"):
            pyd_messages.append(ModelRequest(parts=[SystemPromptPart(content=content)]))
        else:
            pyd_messages.append(ModelRequest(parts=[UserPromptPart(content=content)]))

    return History(messages=pyd_messages)


async def _run_reward_funcs(
    reward_funcs: list[Callable], history: History
) -> list[dict[str, Any]]:
    """Run reward functions and collect results."""
    results = []
    for func in reward_funcs:
        try:
            reward = await func(history=history, final_turn=True, turn=0)
            if reward is not None:
                results.append(
                    {
                        "name": reward.reward_name
                        or getattr(func, "__name__", "unknown"),
                        "score": reward.score,
                        "success": reward.success,
                        "explanation": reward.explanation,
                    }
                )
        except Exception as e:
            logger.warning(
                f"Reward function {getattr(func, '__name__', '?')} failed: {e}"
            )
            results.append(
                {
                    "name": getattr(func, "__name__", "unknown"),
                    "score": 0.0,
                    "success": False,
                    "explanation": f"Error: {e}",
                }
            )
    return results


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class PatronusDialogResourcesServer(SimpleResourcesServer):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: PatronusDialogResourcesServerConfig
    session_envs: dict[str, Any] = Field(default_factory=dict)
    session_tools: dict[str, dict[str, Callable]] = Field(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/tool_call")(self.execute_tool)
        app.post("/close")(self.close)
        return app

    async def seed_session(
        self, request: Request, body: PatronusDialogSeedSessionRequest
    ) -> PatronusDialogSeedSessionResponse:
        raw_task = body.task_data
        domain = raw_task["domain"]
        env_cls = ENVIRONMENT_CLASSES[domain]
        env = env_cls.from_task(raw_task)

        session_id = request.session.get("session_id", "default")
        self.session_envs[session_id] = env
        self.session_tools[session_id] = {
            tool.__name__: tool for tool in env.assistant_tools()
        }

        tool_schemas = [
            FunctionToolParam(**callable_to_tool_schema(tool))
            for tool in env.assistant_tools()
        ]

        logger.info(
            f"Seeded session {session_id}: domain={domain}, "
            f"tools={len(tool_schemas)}, max_turns={env.max_turns()}"
        )

        return PatronusDialogSeedSessionResponse(
            assistant_agent_system_prompt=env.assistant_agent_system_prompt(),
            user_agent_system_prompt=env.user_agent_system_prompt(),
            user_agent_user_prompt=env.user_agent_user_prompt(),
            tool_schemas=tool_schemas,
            max_turns=env.max_turns(),
        )

    async def execute_tool(
        self, request: Request, body: PatronusDialogToolRequest
    ) -> PatronusDialogToolResponse:
        session_id = request.session.get("session_id", "default")
        tools = self.session_tools.get(session_id)
        if not tools:
            return PatronusDialogToolResponse(
                result=f"Error: no session found for {session_id}"
            )

        tool_name = body.tool_name
        tool_fn = tools.get(tool_name)
        if not tool_fn:
            available = list(tools.keys())
            return PatronusDialogToolResponse(
                result=f"Error: unknown tool '{tool_name}'. Available: {available}"
            )

        try:
            result = tool_fn(**body.arguments)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, str):
                return PatronusDialogToolResponse(result=result)
            return PatronusDialogToolResponse(result=json.dumps(result))
        except Exception as e:
            logger.warning(f"Tool {tool_name} failed: {e}")
            return PatronusDialogToolResponse(result=f"Error: {e}")

    async def verify(
        self, request: Request, body: PatronusDialogVerifyRequest
    ) -> PatronusDialogVerifyResponse:
        session_id = request.session.get("session_id", "default")
        env = self.session_envs.get(session_id)

        if not env:
            raise ValueError(f"No environment found for session {session_id}")

        # Convert pre-built histories to pydantic_ai History objects
        dialog_history = _messages_to_history(body.dialog_history)
        assistant_history = _messages_to_history(body.assistant_history)
        user_history = _messages_to_history(body.user_history)

        # Run each reward group against its corresponding history
        dialog_results = await _run_reward_funcs(
            env.dialog_reward_funcs(), dialog_history
        )
        assistant_results = await _run_reward_funcs(
            env.assistant_reward_funcs(), assistant_history
        )
        user_results = await _run_reward_funcs(env.user_reward_funcs(), user_history)

        # Aggregate: all rewards must be 1.0 (pass) or final reward is 0.0
        all_results = dialog_results + assistant_results + user_results
        scores = [r["score"] for r in all_results if r["score"] is not None]
        aggregate_reward = 1.0 if scores and all(s == 1.0 for s in scores) else 0.0

        reward_details = {
            "dialog_rewards": dialog_results,
            "assistant_rewards": assistant_results,
            "user_rewards": user_results,
        }

        logger.info(
            f"Verify session {session_id}: reward={aggregate_reward:.3f}, details={reward_details}"
        )

        return PatronusDialogVerifyResponse(
            reward=aggregate_reward,
            reward_details=reward_details,
        )

    async def close(self, request: Request) -> dict[str, str]:
        """Clean up session state."""
        session_id = request.session.get("session_id", "default")
        self.session_envs.pop(session_id, None)
        self.session_tools.pop(session_id, None)
        logger.info(f"Closed session {session_id}")
        return {"status": "ok"}


if __name__ == "__main__":
    PatronusDialogResourcesServer.run_webserver()

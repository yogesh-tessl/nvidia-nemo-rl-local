"""Patronus Dialog agent server for NeMo-Gym.

Implements a dual-control turn loop: alternates between a user model (environment)
and an assistant/policy model (training target). The assistant can call tools
on the resource server. Only the policy model's token IDs are tracked for training.
"""

import json
import logging
import time
from typing import Any
from uuid import uuid4

from fastapi import Request, Response
from nemo_gym.base_resources_server import (
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
)
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
    Body,
    SimpleResponsesAPIAgent,
)
from nemo_gym.config_types import ModelServerRef, ResourcesServerRef
from nemo_gym.openai_utils import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_utils import get_response_json, raise_for_status
from pydantic import ConfigDict, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config & request/response schemas
# ---------------------------------------------------------------------------


class PatronusDialogAgentConfig(BaseResponsesAPIAgentConfig):
    resources_server: ResourcesServerRef
    model_server: ModelServerRef  # assistant (policy) — training target
    user_model_server: ModelServerRef  # user (environment)
    max_turns: int = 50
    stop_token: str = "###STOP###"


class PatronusDialogRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class PatronusDialogVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class PatronusDialogVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    reward_details: dict[str, Any] = Field(default_factory=dict)
    user_agent_trajectory: list[dict[str, Any]] = Field(default_factory=list)
    dialog_transcript: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_default_response_object() -> dict[str, Any]:
    """Create a skeleton NeMoGymResponse dict."""
    return {
        "id": f"resp_{uuid4()}",
        "created_at": int(time.time()),
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "model": "dialog-agent",
        "object": "response",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "background": False,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "previous_response_id": None,
        "prompt": None,
        "reasoning": {"effort": None, "generate_summary": None, "summary": None},
        "service_tier": "default",
        "status": "completed",
        "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "top_logprobs": 0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0,
        },
        "user": None,
        "prompt_cache_key": None,
        "safety_identifier": None,
        "store": True,
    }


def _extract_text_from_response(response_json: dict) -> str:
    """Extract text content from a NeMo-Gym model response."""
    for item in response_json.get("output", []):
        if item.get("type") == "message" and item.get("role") == "assistant":
            for content_part in item.get("content", []):
                if (
                    isinstance(content_part, dict)
                    and content_part.get("type") == "output_text"
                ):
                    return content_part.get("text", "")
    return ""


def _extract_function_calls(response_json: dict) -> list[dict]:
    """Extract function call items from a model response."""
    return [
        item
        for item in response_json.get("output", [])
        if item.get("type") == "function_call"
    ]


# ---------------------------------------------------------------------------
# Agent server
# ---------------------------------------------------------------------------


class PatronusDialogAgent(SimpleResponsesAPIAgent):
    config: PatronusDialogAgentConfig

    async def _call_model(
        self,
        *,
        model_server_name: str,
        system_instructions: str,
        conversation: list[dict],
        tools: list[dict] | None = None,
        cookies: Any = None,
        sampling_params: dict[str, Any] | None = None,
    ) -> tuple[dict, Any]:
        """Call a model server with conversation context.

        Returns (response_json, updated_cookies).
        """
        input_messages: list[dict] = [
            {"role": "developer", "content": system_instructions, "type": "message"},
        ]
        input_messages.extend(conversation)

        body = {
            "input": input_messages,
        }
        if tools:
            body["tools"] = tools
        if sampling_params:
            body.update(sampling_params)

        response = await self.server_client.post(
            server_name=model_server_name,
            url_path="/v1/responses",
            json=body,
            cookies=cookies,
        )
        await raise_for_status(response)
        response_json = await get_response_json(response)
        return response_json, response.cookies

    async def _run_assistant_turn(
        self,
        *,
        assistant_agent_system_prompt: str,
        conversation: list[dict],
        tools: list[dict],
        all_outputs: list[dict],
        model_cookies: Any,
        resources_cookies: Any,
        sampling_params: dict[str, Any] | None = None,
    ) -> tuple[str, list[dict], Any, Any]:
        """Run the assistant (policy) model turn, including any tool call loops.

        Returns (assistant_text, updated_conversation, model_cookies, resources_cookies).
        """
        while True:
            response_json, model_cookies = await self._call_model(
                model_server_name=self.config.model_server.name,
                system_instructions=assistant_agent_system_prompt,
                conversation=conversation,
                tools=tools,
                cookies=model_cookies,
                sampling_params=sampling_params,
            )

            output_items = response_json.get("output", [])
            all_outputs.extend(output_items)

            fn_calls = _extract_function_calls(response_json)
            text = _extract_text_from_response(response_json)

            if not fn_calls:
                if text:
                    conversation.append(
                        {"role": "assistant", "content": text, "type": "message"}
                    )
                return text, conversation, model_cookies, resources_cookies

            for fc in fn_calls:
                tool_name = fc.get("name", "")
                call_id = fc.get("call_id", "")
                try:
                    arguments = json.loads(fc.get("arguments", "{}"))
                except json.JSONDecodeError:
                    arguments = {}

                api_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/tool_call",
                    json={"tool_name": tool_name, "arguments": arguments},
                    cookies=resources_cookies,
                )
                resources_cookies = {**resources_cookies, **api_response.cookies}
                tool_output = (await api_response.content.read()).decode()

                try:
                    tool_result = json.loads(tool_output).get("result", tool_output)
                except (json.JSONDecodeError, AttributeError):
                    tool_result = tool_output

                conversation.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": tool_name,
                        "arguments": fc.get("arguments", "{}"),
                    }
                )
                fc_output = {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": str(tool_result),
                }
                conversation.append(fc_output)
                all_outputs.append(fc_output)

    async def _run_user_turn(
        self,
        *,
        user_agent_system_prompt: str,
        conversation: list[dict],
        user_prompt: str | None = None,
        cookies: Any = None,
    ) -> tuple[str, list[dict], Any]:
        """Run the user model turn.

        Returns (user_text, updated_conversation, updated_cookies).
        Also appends the full user model input/output to user_agent_trajectory.
        """
        # Build user model's view: flip roles so user model sees itself as "assistant"
        user_view: list[dict] = []
        for msg in conversation:
            if msg.get("type") == "message":
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    user_view.append(
                        {"role": "assistant", "content": content, "type": "message"}
                    )
                elif role == "assistant":
                    user_view.append(
                        {"role": "user", "content": content, "type": "message"}
                    )
                else:
                    user_view.append(msg)

        if user_prompt:
            user_view.append(
                {"role": "user", "content": user_prompt, "type": "message"}
            )

        response_json, cookies = await self._call_model(
            model_server_name=self.config.user_model_server.name,
            system_instructions=user_agent_system_prompt,
            conversation=user_view,
            cookies=cookies,
        )

        user_text = _extract_text_from_response(response_json)

        if user_text:
            conversation.append(
                {"role": "user", "content": user_text, "type": "message"}
            )

        return user_text, conversation, cookies

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        """Not directly used — dialog agent uses /run for the full loop."""
        raise NotImplementedError(
            "PatronusDialogAgent does not support /v1/responses directly. Use /run."
        )

    async def run(
        self, request: Request, body: PatronusDialogRunRequest
    ) -> PatronusDialogVerifyResponse:
        """Full dual-control dialog loop: seed -> user/assistant turns -> verify."""
        resources_cookies = request.cookies

        # 1. Seed session on resource server
        seed_response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=body.model_dump(),
            cookies=resources_cookies,
        )
        await raise_for_status(seed_response)
        seed_data = await get_response_json(seed_response)
        resources_cookies = {**resources_cookies, **seed_response.cookies}

        assistant_model_cookies = None
        user_model_cookies = None

        try:
            return await self._run_dialog(
                body=body,
                seed_data=seed_data,
                resources_cookies=resources_cookies,
                assistant_model_cookies=assistant_model_cookies,
                user_model_cookies=user_model_cookies,
            )
        finally:
            # Always close the session to free resources
            try:
                await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/close",
                    json={},
                    cookies=resources_cookies,
                )
            except Exception:
                logger.warning("Failed to close resource server session")

    async def _run_dialog(
        self,
        *,
        body: PatronusDialogRunRequest,
        seed_data: dict,
        resources_cookies: Any,
        assistant_model_cookies: Any,
        user_model_cookies: Any,
    ) -> PatronusDialogVerifyResponse:
        """Inner dialog loop, separated so /run can wrap it in try/finally."""
        assistant_agent_system_prompt = seed_data["assistant_agent_system_prompt"]
        user_agent_system_prompt = seed_data["user_agent_system_prompt"]
        user_agent_user_prompt = seed_data["user_agent_user_prompt"]
        tools = seed_data.get("tool_schemas", [])
        max_turns = min(seed_data.get("max_turns", 50), self.config.max_turns)
        stop_token = self.config.stop_token

        # Extract sampling params from the original request so model calls use
        # the same temperature/top_p that NeMo RL's generation config expects.
        rcp_dict = body.responses_create_params.model_dump(include={"temperature", "top_p"}, exclude_none=True)
        sampling_params = rcp_dict or None

        logger.info(f"Dialog session seeded: tools={len(tools)}, max_turns={max_turns}")

        # 2. Conversation state
        conversation: list[dict] = []
        all_outputs: list[dict] = []
        dialog_transcript: list[dict] = []

        # 3. First user turn
        user_text, conversation, user_model_cookies = await self._run_user_turn(
            user_agent_system_prompt=user_agent_system_prompt,
            conversation=conversation,
            user_prompt=user_agent_user_prompt,
            cookies=user_model_cookies,
        )
        # First user message goes into input (not output) — it's the prompt to the assistant
        dialog_transcript.append({"role": "user", "content": user_text})

        if stop_token in (user_text or ""):
            logger.info("Stop token found in first user message")

        # 4. Turn loop
        for turn in range(max_turns):
            # 4a. Assistant turn (with tool calling)
            (
                assistant_text,
                conversation,
                assistant_model_cookies,
                resources_cookies,
            ) = await self._run_assistant_turn(
                assistant_agent_system_prompt=assistant_agent_system_prompt,
                conversation=conversation,
                tools=tools,
                all_outputs=all_outputs,
                model_cookies=assistant_model_cookies,
                resources_cookies=resources_cookies,
                sampling_params=sampling_params or None,
            )

            if assistant_text:
                dialog_transcript.append(
                    {"role": "assistant", "content": assistant_text}
                )

            if stop_token in (assistant_text or ""):
                logger.info(f"Stop token in assistant response at turn {turn}")
                break

            # 4b. User turn
            user_text, conversation, user_model_cookies = await self._run_user_turn(
                user_agent_system_prompt=user_agent_system_prompt,
                conversation=conversation,
                cookies=user_model_cookies,
            )
            all_outputs.append(
                {"role": "user", "content": user_text or "", "type": "message"}
            )
            if user_text:
                dialog_transcript.append({"role": "user", "content": user_text})

            if stop_token in (user_text or ""):
                logger.info(f"Stop token in user response at turn {turn}")
                break
        else:
            logger.info(f"Max turns ({max_turns}) reached")

        # 5. Build the 3 histories for verify

        # Dialog history: full conversation (both agents + tool calls)
        dialog_history = list(conversation)

        # Assistant history: system prompt + conversation from assistant's perspective
        assistant_history = [
            {
                "role": "developer",
                "content": assistant_agent_system_prompt,
                "type": "message",
            },
            *conversation,
        ]

        # User history: system prompt + conversation with flipped roles (no tool calls)
        user_agent_trajectory = [
            {
                "role": "developer",
                "content": user_agent_system_prompt,
                "type": "message",
            },
        ]
        for msg in conversation:
            if msg.get("type") == "message":
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    user_agent_trajectory.append(
                        {"role": "assistant", "content": content, "type": "message"}
                    )
                elif role == "assistant":
                    user_agent_trajectory.append(
                        {"role": "user", "content": content, "type": "message"}
                    )

        # 6. Build NeMoGymResponse
        response_dict = _get_default_response_object()
        response_dict["output"] = all_outputs
        response_dict["model"] = "patronus-dialog-agent"

        # 7. Build responses_create_params from assistant's perspective
        first_user_message = conversation[0]["content"] if conversation else ""
        input_messages = [
            {
                "role": "developer",
                "content": assistant_agent_system_prompt,
                "type": "message",
            },
            {"role": "user", "content": first_user_message, "type": "message"},
        ]

        # 8. Verify — send the 3 histories directly
        verify_body = {
            "dialog_history": dialog_history,
            "assistant_history": assistant_history,
            "user_history": user_agent_trajectory,
        }

        verify_response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/verify",
            json=verify_body,
            cookies=resources_cookies,
        )
        await raise_for_status(verify_response)
        verify_json = await get_response_json(verify_response)

        # 9. Build final response
        result = {
            **verify_json,
            "responses_create_params": {
                "input": input_messages,
                "tools": tools,
            },
            "response": response_dict,
            "user_agent_trajectory": user_agent_trajectory,
            "dialog_transcript": dialog_transcript,
        }

        logger.info(f"Dialog completed: reward={verify_json.get('reward', 'N/A')}")

        return PatronusDialogVerifyResponse.model_validate(result)


if __name__ == "__main__":
    PatronusDialogAgent.run_webserver()

"""Patronus Dialog agent server for NeMo-Gym.

Implements a dual-control turn loop: alternates between a user model (environment)
and an assistant/policy model (training target). The assistant can call tools
on the resource server. Only the policy model's token IDs are tracked for training.
"""

import logging
import time
from typing import Any
from uuid import uuid4

from agents import Agent, DialogController, ServerHandle
from fastapi import Request, Response
from openai.types.responses import ToolParam
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.base_resources_server import BaseRunRequest, BaseVerifyResponse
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


class PatronusDialogVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    reward: float
    reward_avg: float = 0.0
    reward_explanation: str = ""
    reward_details: dict[str, Any] = Field(default_factory=dict)
    user_agent_trajectory: list[dict[str, Any]] = Field(default_factory=list)
    dialog_transcript: list[dict[str, Any]] = Field(default_factory=list)


class SeedSessionResponse(BaseModel):
    """Typed seed_session response from the resource server."""

    assistant_agent_system_prompt: str
    user_agent_system_prompt: str
    user_agent_user_prompt: str
    assistant_tool_schemas: list[ToolParam] = Field(default_factory=list)
    user_tool_schemas: list[ToolParam] = Field(default_factory=list)
    max_turns: int = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_reward_explanation(reward: float, reward_details: dict[str, Any]) -> str:
    """Build a short explanation of the reward.

    Final reward is 1.0 only if ALL sub-rewards score 1.0 (logical AND).
    """
    parts: list[str] = []
    for results in reward_details.values():
        for r in results:
            status = "PASS" if r.get("score") == 1.0 else "FAIL"
            parts.append(f"{r.get('name', '?')}={status}")

    checks = ", ".join(parts) if parts else "no checks"
    if reward == 1.0:
        return f"reward=1.0 - all passed ({checks})"
    return f"reward=0.0 - failed, all must pass ({checks})"


def _get_default_response_object() -> dict[str, Any]:
    """Create a skeleton NeMoGymResponse dict."""
    return {
        "id": f"resp_{uuid4()}",
        "created_at": int(time.time()),
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "model": "patronus-dialog-agent",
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


# ---------------------------------------------------------------------------
# Agent server
# ---------------------------------------------------------------------------


class PatronusDialogAgent(SimpleResponsesAPIAgent):
    config: PatronusDialogAgentConfig

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        """Not directly used — dialog agent uses /run for the full loop."""
        raise NotImplementedError("PatronusDialogAgent does not support /v1/responses directly. Use /run.")

    async def run(self, request: Request, body: PatronusDialogRunRequest) -> PatronusDialogVerifyResponse:
        """Full dual-control dialog loop: seed -> dialog -> verify -> close."""

        # Server handles
        resources_server = ServerHandle(self.server_client, self.config.resources_server.name, request.cookies)
        assistant_model_server = ServerHandle(self.server_client, self.config.model_server.name)
        user_model_server = ServerHandle(self.server_client, self.config.user_model_server.name)

        # Seed session
        seed = await resources_server.post("/seed_session", body, response_cls=SeedSessionResponse)
        max_turns = min(seed.max_turns, self.config.max_turns)
        logger.info(
            f"Dialog session seeded: assistant_tools={len(seed.assistant_tool_schemas)}, "
            f"user_tools={len(seed.user_tool_schemas)}, max_turns={max_turns}"
        )

        # Extract sampling params (temperature, top_p, etc.) from the incoming
        # responses_create_params so they propagate to every per-turn model call.
        # Without this, the colocated vLLM asserts a mismatch between the request
        # and the GRPO generation config.  Structural fields (input, tools, etc.)
        # are rebuilt per turn and must not be forwarded.
        _STRUCTURAL_FIELDS = {"input", "tools", "tool_choice", "model", "instructions"}
        sampling_params = {
            k: v
            for k, v in body.responses_create_params.model_dump(exclude_unset=True).items()
            if k not in _STRUCTURAL_FIELDS
        }

        # Create agents and run dialog
        user_agent = Agent(
            system_prompt=seed.user_agent_system_prompt,
            model=user_model_server,
            resources=resources_server,
            tool_schemas=seed.user_tool_schemas,
        )
        assistant_agent = Agent(
            system_prompt=seed.assistant_agent_system_prompt,
            model=assistant_model_server,
            resources=resources_server,
            tool_schemas=seed.assistant_tool_schemas,
            sampling_params=sampling_params,
        )
        controller = DialogController(
            user=user_agent,
            assistant=assistant_agent,
            max_turns=max_turns,
            stop_token=self.config.stop_token,
        )

        await controller.run(seed.user_agent_user_prompt)

        # Verify
        verify_body = {
            "dialog_history": [item.model_dump(mode="json") for item in controller.history],
            "assistant_history": [item.model_dump(mode="json") for item in assistant_agent.history],
            "user_history": [item.model_dump(mode="json") for item in user_agent.history],
        }
        verify_json = await resources_server.post("/verify", verify_body)

        # Build typed response
        # responses_create_params = assistant's initial input (system prompt + first user message)
        assistant_history = assistant_agent.history
        first_user_idx = next(
            (i for i, item in enumerate(assistant_history) if getattr(item, "role", None) == "user"),
            0,
        )
        responses_create_params = NeMoGymResponseCreateParamsNonStreaming(
            input=assistant_history[: first_user_idx + 1],
            tools=seed.assistant_tool_schemas,
            **sampling_params,
        )

        response_dict = _get_default_response_object()
        # output = everything after the initial input (system prompt + first user message)
        response_dict["output"] = [item.model_dump(mode="json") for item in assistant_history[first_user_idx + 1 :]]
        response = NeMoGymResponse.model_validate(response_dict)

        reward = verify_json.get("reward", 0.0)
        reward_details = verify_json.get("reward_details", {})

        # Compute average over all sub-reward scores
        all_scores = [
            r.get("score", 0.0)
            for results in reward_details.values()
            for r in results
            if r.get("score") is not None
        ]
        reward_avg = sum(all_scores) / len(all_scores) if all_scores else 0.0

        result = PatronusDialogVerifyResponse(
            responses_create_params=responses_create_params,
            response=response,
            reward=reward,
            reward_avg=reward_avg,
            reward_explanation=_build_reward_explanation(reward, reward_details),
            reward_details=reward_details,
            user_agent_trajectory=[item.model_dump(mode="json") for item in user_agent.history],
            dialog_transcript=[item.model_dump(mode="json") for item in controller.history],
        )

        logger.info(f"Dialog completed: reward={result.reward}")

        # Close session
        await resources_server.post("/close")

        return result


if __name__ == "__main__":
    PatronusDialogAgent.run_webserver()

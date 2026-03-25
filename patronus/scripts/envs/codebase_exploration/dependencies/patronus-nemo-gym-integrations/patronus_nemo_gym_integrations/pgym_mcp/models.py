"""PGym MCP models based on RFC 0102 simplified shapes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


class SystemPromptPart(BaseModel):
    part_kind: Literal["system-prompt"]
    content: str


class UserPromptPart(BaseModel):
    part_kind: Literal["user-prompt"]
    content: str


class ThinkingPart(BaseModel):
    part_kind: Literal["thinking"]
    content: str


class ToolCallPart(BaseModel):
    part_kind: Literal["tool-call"]
    tool_name: str
    args: dict[str, Any]
    tool_call_id: str | None = None


class ToolReturnPart(BaseModel):
    part_kind: Literal["tool-return"]
    tool_name: str | None = None
    tool_call_id: str | None = None
    content: str


class AssistantTextPart(BaseModel):
    part_kind: Literal["text"]
    content: str


RequestPart = SystemPromptPart | UserPromptPart | ToolReturnPart
ResponsePart = ThinkingPart | ToolCallPart | AssistantTextPart


class RequestMessage(BaseModel):
    kind: Literal["request"]
    parts: list[RequestPart]


class ResponseMessage(BaseModel):
    kind: Literal["response"]
    parts: list[ResponsePart]


class PGymHistory(BaseModel):
    messages: list[RequestMessage | ResponseMessage]


class PGymReward(BaseModel):
    score: float
    subrewards: list[PGymReward] | None = None
    explanation: str | None = None
    success: bool | None = None
    text_output: str | None = None
    metadata: dict[str, Any] | None = None
    reward_name: str | None = None
    reward_description: str | None = None


class PGymSetupObject(BaseModel):
    user_prompt: str
    system_prompt: str | None = None
    developer_prompt: str | None = None
    available_tools: list[str] | None = None

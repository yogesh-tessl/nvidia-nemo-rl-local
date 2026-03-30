# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import time
from typing import Any
from uuid import uuid4

from nemo_gym.openai_utils import (
    NeMoGymMessage,
    NeMoGymResponseOutputMessageForTraining,
    NeMoGymResponseOutputText,
)
from openai.types.responses.response_input_text_param import ResponseInputTextParam


def get_default_response_object() -> dict[str, Any]:
    return {
        "id": f"resp_{uuid4()}",
        "created_at": int(time.time()),
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "object": "response",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "background": False,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "previous_response_id": None,
        "prompt": None,
        "reasoning": {
            "effort": None,
            "generate_summary": None,
            "summary": None,
        },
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


def oai_history_to_nemo_output(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI message history from the external library into NeMo-Gym response output format."""
    nemo_outputs = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")

        if role in ("system", "user"):
            wrapped = NeMoGymMessage(
                content=[
                    ResponseInputTextParam(
                        type="input_text",
                        text=content if isinstance(content, str) else str(content),
                    )
                ],
                role=role,
                status="completed",
                type="message",
            )
            nemo_outputs.append(wrapped.model_dump())

        elif role == "assistant":
            text = content if isinstance(content, str) else str(content)
            wrapped = NeMoGymResponseOutputMessageForTraining(
                id=f"cht_{uuid4()}",
                content=[
                    NeMoGymResponseOutputText(
                        annotations=[],
                        text=text,
                        type="output_text",
                        logprobs=None,
                    ),
                ],
                role=role,
                status="completed",
                type="message",
                prompt_token_ids=[],
                generation_token_ids=[],
                generation_log_probs=[],
            )
            nemo_outputs.append(wrapped.model_dump())

    return nemo_outputs

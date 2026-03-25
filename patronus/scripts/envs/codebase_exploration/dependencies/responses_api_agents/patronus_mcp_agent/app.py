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
import asyncio
import itertools
import os
import sys
from asyncio import Semaphore
from typing import Any, Callable

import ray
from fastapi import Body, FastAPI
from nemo_gym.base_resources_server import BaseRunRequest, BaseVerifyResponse
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.config_types import ModelServerRef, ResourcesServerRef
from nemo_gym.openai_utils import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_utils import ServerClient, get_first_server_config_dict
from pydantic import ConfigDict, Field
from responses_api_agents.patronus_mcp_agent.utils import get_default_response_object


class PatronusMCPAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    resources_server: ResourcesServerRef
    docker_image: str = Field(
        description="Docker image used to run the MCP sandbox environment."
    )
    container_entrypoint_args: list[str] = Field(
        default_factory=list,
        description="Command executed inside the container to start the MCP server.",
    )
    env_passthrough: list[str] = Field(
        default_factory=list,
        description="Host environment variable names forwarded to the container runtime.",
    )
    max_turns: int = Field(
        default=20, description="Maximum model-tool loop turns per task run."
    )
    concurrency: int = Field(
        default=3, description="Maximum concurrent /run requests handled by this agent."
    )
    container_runtime: str = Field(
        default="docker",
        description="Container runtime: docker, singularity, or apptainer.",
    )


class PatronusMCPRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class PatronusMCPVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    reward_payload: dict[str, Any] | None = Field(
        default=None,
        description="Raw run_reward payload returned by the MCP environment.",
    )


@ray.remote(
    scheduling_strategy="SPREAD",
    runtime_env={
        "py_executable": sys.executable,
    },
)
def runner_ray_remote(
    runner: Callable,
    params: dict[str, Any],
    api_key: str,
    env_values: dict[str, str],
) -> Any:
    for k, v in env_values.items():
        os.environ[k] = v
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    return asyncio.run(runner(**params))


class PatronusMCPAgent(SimpleResponsesAPIAgent):
    config: PatronusMCPAgentConfig
    sem: Semaphore | None = None
    _url_cycle: itertools.cycle | None = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        app.post("/v1/responses")(self.responses)
        app.post("/run")(self.run)
        return app

    async def responses(
        self, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        raise NotImplementedError

    async def run(self, body: PatronusMCPRunRequest) -> PatronusMCPVerifyResponse:
        async with self.sem:
            from patronus_nemo_gym_integrations.pgym_mcp.entrypoint import (
                run_pgym_mcp_env,
            )

            model_server_name = self.config.model_server.name
            global_config_dict = (
                ServerClient.load_from_global_config().global_config_dict
            )

            model_server_config = get_first_server_config_dict(
                global_config_dict,
                model_server_name,
            )

            policy_model_name = global_config_dict["policy_model_name"]

            # Use the upstream model API directly (not the NeMo-Gym model server proxy)
            # because the external library's tool schemas may not pass the proxy's strict validation.
            # NeMo RL sets policy_base_url as a list of URLs (one per DP vLLM instance).
            # Round-robin across instances so multi-GPU setups get load distribution.
            policy_base_urls = global_config_dict.get("policy_base_url", "")
            if isinstance(policy_base_urls, (list, tuple)):
                if self._url_cycle is None:
                    self._url_cycle = itertools.cycle(
                        [str(u) for u in policy_base_urls]
                    )
                policy_base_url = next(self._url_cycle)
            else:
                policy_base_url = str(policy_base_urls)
            api_key = global_config_dict.get("policy_api_key", "") or os.getenv(
                "OPENAI_API_KEY", ""
            )

            # Extract task_data from the extra fields on the request body
            body_dict = body.model_dump()
            task_data = body_dict.get("task_data", {})

            # Collect environment values to pass through to the Ray worker
            env_values = {}
            for key in self.config.env_passthrough:
                value = os.getenv(key)
                if value is not None:
                    env_values[key] = value

            params = dict(
                task_data=task_data,
                runtime=self.config.container_runtime,
                image=self.config.docker_image,
                cmd=self.config.container_entrypoint_args,
                env_passthrough=self.config.env_passthrough,
                agent_config={
                    "model": policy_model_name,
                    "openai_base_url": policy_base_url,
                    "max_turns": self.config.max_turns,
                },
            )

            try:
                future = runner_ray_remote.remote(
                    run_pgym_mcp_env, params, api_key, env_values
                )
                result = await asyncio.to_thread(ray.get, future)

                reward = result.get("reward")
                if not isinstance(reward, (int, float)):
                    reward = 0.0

                history_messages = result.get("history", [])

            except Exception as e:
                print(f"Error running patronus mcp env: {e}")
                result = None
                reward = 0.0
                history_messages = []

            # Split history into input (from setup_task: 0-3 leading system/developer/user
            # messages) and output (model actions from the first function_call onwards).
            input_roles = {"system", "developer", "user"}
            input_count = 0
            for msg in history_messages:
                if msg.get("role") in input_roles and msg.get("type") == "message":
                    input_count += 1
                else:
                    break
            input_messages = history_messages[:input_count]
            output_messages = history_messages[input_count:]

            response = get_default_response_object()
            response["model"] = policy_model_name
            response["output"] = output_messages

            # Populate responses_create_params.input with the environment's initial prompt.
            rcp = body.responses_create_params.model_dump()
            rcp["input"] = input_messages

            verify_response = PatronusMCPVerifyResponse(
                responses_create_params=rcp,
                reward=float(reward),
                response=response,
                reward_payload=result.get("reward_raw") if result else None,
            )

            return verify_response


if __name__ == "__main__":
    PatronusMCPAgent.run_webserver()

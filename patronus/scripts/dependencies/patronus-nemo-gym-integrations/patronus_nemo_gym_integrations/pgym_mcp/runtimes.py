"""Runtime strategy implementations for launching MCP servers."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol

Runtime = Literal["docker", "singularity", "apptainer"]


@dataclass(frozen=True)
class RuntimeLaunch:
    command: str
    args: list[str]
    redacted_cmd: list[str]
    cleanup_target: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)


class MCPRuntime(Protocol):
    def build_launch(
        self,
        *,
        image: str,
        cmd: Sequence[str],
        env_passthrough: Sequence[str],
        env_values: Mapping[str, str],
    ) -> RuntimeLaunch: ...

    async def cleanup(self, launch: RuntimeLaunch) -> None: ...


class DockerRuntime:
    def build_launch(
        self,
        *,
        image: str,
        cmd: Sequence[str],
        env_passthrough: Sequence[str],
        env_values: Mapping[str, str],
    ) -> RuntimeLaunch:
        run_id = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
        container_name = f"pgym-mcp-{run_id}"
        launch_cmd: list[str] = ["docker", "run", "-i", "--rm", "--name", container_name]
        for name in env_passthrough:
            launch_cmd.extend(["-e", name])
        launch_cmd.append(image)
        launch_cmd.extend(cmd)
        return RuntimeLaunch(
            command=launch_cmd[0],
            args=launch_cmd[1:],
            redacted_cmd=self._redact_launch_cmd(launch_cmd),
            cleanup_target=container_name,
            extra_env=dict(env_values),
        )

    async def cleanup(self, launch: RuntimeLaunch) -> None:
        if not launch.cleanup_target:
            return
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "rm",
            "-f",
            launch.cleanup_target,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.communicate()

    def _redact_launch_cmd(self, launch_cmd: Sequence[str]) -> list[str]:
        redacted: list[str] = []
        for arg in launch_cmd:
            if arg.startswith("OPENAI_API_KEY="):
                redacted.append("OPENAI_API_KEY=[REDACTED]")
            else:
                redacted.append(arg)
        return redacted


class SingularityRuntime:
    """Singularity runtime using SINGULARITYENV_ prefix for secure env passing.

    With --cleanenv, singularity strips the host environment from the container.
    Instead of --env KEY=VALUE (which leaks secrets in ps/cmdline), we set
    SINGULARITYENV_<NAME>=<value> in the process environment. Singularity
    injects these into the container even with --cleanenv.
    """

    def build_launch(
        self,
        *,
        image: str,
        cmd: Sequence[str],
        env_passthrough: Sequence[str],
        env_values: Mapping[str, str],
    ) -> RuntimeLaunch:
        launch_cmd: list[str] = ["singularity", "exec", "--cleanenv", "--writable-tmpfs"]
        launch_cmd.append(image)
        launch_cmd.extend(cmd)

        extra_env: dict[str, str] = {}
        for name in env_passthrough:
            if name in env_values:
                extra_env[f"SINGULARITYENV_{name}"] = env_values[name]

        return RuntimeLaunch(
            command=launch_cmd[0],
            args=launch_cmd[1:],
            redacted_cmd=launch_cmd[:],
            extra_env=extra_env,
        )

    async def cleanup(self, launch: RuntimeLaunch) -> None:
        return


class ApptainerRuntime:
    """Apptainer runtime using APPTAINERENV_ prefix for secure env passing.

    Same approach as SingularityRuntime — uses APPTAINERENV_<NAME> in process
    environment instead of --env on the command line.
    """

    def build_launch(
        self,
        *,
        image: str,
        cmd: Sequence[str],
        env_passthrough: Sequence[str],
        env_values: Mapping[str, str],
    ) -> RuntimeLaunch:
        launch_cmd: list[str] = ["apptainer", "exec", "--cleanenv", "--writable-tmpfs"]
        launch_cmd.append(image)
        launch_cmd.extend(cmd)

        extra_env: dict[str, str] = {}
        for name in env_passthrough:
            if name in env_values:
                extra_env[f"APPTAINERENV_{name}"] = env_values[name]

        return RuntimeLaunch(
            command=launch_cmd[0],
            args=launch_cmd[1:],
            redacted_cmd=launch_cmd[:],
            extra_env=extra_env,
        )

    async def cleanup(self, launch: RuntimeLaunch) -> None:
        return


def get_runtime(runtime: Runtime) -> MCPRuntime:
    if runtime == "docker":
        return DockerRuntime()
    if runtime == "singularity":
        return SingularityRuntime()
    if runtime == "apptainer":
        return ApptainerRuntime()
    raise ValueError(f"Unsupported runtime: {runtime}")

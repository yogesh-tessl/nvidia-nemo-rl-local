#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for prepare-config.py."""

import subprocess
import textwrap
from pathlib import Path

import yaml

SCRIPT = Path(__file__).parent / "prepare-config.py"

SAMPLE_CONFIG = textwrap.dedent("""\
    data:
      train:
        data_path: /mnt/s3/data/train.jsonl
      validation:
        data_path: /mnt/s3/data/test.jsonl
    checkpointing:
      enabled: true
      checkpoint_dir: /mnt/s3/ckpt/run-1
    logger:
      log_dir: logs
""")


def _run(
    tmp_path: Path, config_text: str, overrides: list[str] | None = None
) -> tuple[dict, dict[str, str], int]:
    """Run prepare-config.py and return (output_config, env_vars, returncode)."""
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "output.yaml"
    env_path = tmp_path / "mount_paths.env"
    config_path.write_text(config_text)

    cmd = [
        "python3",
        str(SCRIPT),
        "--config-path",
        str(config_path),
        "--output-path",
        str(output_path),
        "--env-output",
        str(env_path),
    ]
    for ov in overrides or []:
        cmd += ["--override", ov]

    result = subprocess.run(cmd, capture_output=True, text=True)

    output_config = {}
    if output_path.exists():
        output_config = yaml.safe_load(output_path.read_text()) or {}

    env_vars = {}
    if env_path.exists():
        for line in env_path.read_text().strip().splitlines():
            k, _, v = line.partition("=")
            env_vars[k] = v

    return output_config, env_vars, result.returncode


def test_passthrough_no_overrides(tmp_path: Path):
    """Config is written through unchanged when no overrides are given."""
    config, env, rc = _run(tmp_path, SAMPLE_CONFIG)
    assert rc == 0
    assert config["data"]["train"]["data_path"] == "/mnt/s3/data/train.jsonl"
    assert config["data"]["validation"]["data_path"] == "/mnt/s3/data/test.jsonl"
    assert env["CHECKPOINT_MOUNT"] == "/mnt/s3/ckpt/run-1"
    assert env["LOG_DIR_MOUNT"] == "/mnt/s3/ckpt/logs"


def test_overrides_applied(tmp_path: Path):
    """Overrides replace values using dotted key paths."""
    config, env, rc = _run(
        tmp_path,
        SAMPLE_CONFIG,
        [
            "data.train.data_path=/mnt/data/new_train.jsonl",
            "checkpointing.checkpoint_dir=/mnt/data/ckpt/run-2",
        ],
    )
    assert rc == 0
    assert config["data"]["train"]["data_path"] == "/mnt/data/new_train.jsonl"
    assert config["checkpointing"]["checkpoint_dir"] == "/mnt/data/ckpt/run-2"
    assert env["CHECKPOINT_MOUNT"] == "/mnt/data/ckpt/run-2"
    assert env["LOG_DIR_MOUNT"] == "/mnt/data/ckpt/logs"


def test_override_creates_nested_keys(tmp_path: Path):
    """Overrides can create intermediate dicts that don't exist yet."""
    config, _, rc = _run(
        tmp_path,
        SAMPLE_CONFIG,
        [
            "new_section.nested.key=value123",
        ],
    )
    assert rc == 0
    assert config["new_section"]["nested"]["key"] == "value123"


def test_missing_checkpoint_dir_fails(tmp_path: Path):
    """Fails when checkpointing.checkpoint_dir is not in the config."""
    minimal = textwrap.dedent("""\
        data:
          train:
            data_path: /mnt/s3/data/train.jsonl
    """)
    _, _, rc = _run(tmp_path, minimal)
    assert rc == 1


def test_bad_override_syntax_fails(tmp_path: Path):
    """Fails when override doesn't contain '='."""
    _, _, rc = _run(tmp_path, SAMPLE_CONFIG, ["bad-override-no-equals"])
    assert rc == 1


def test_various_mount_prefixes(tmp_path: Path):
    """Works with mount paths that aren't /mnt/s3/."""
    config_text = textwrap.dedent("""\
        data:
          train:
            data_path: /mnt/efs/data/train.jsonl
        checkpointing:
          checkpoint_dir: /mnt/efs/ckpt/run-1
    """)
    config, env, rc = _run(tmp_path, config_text)
    assert rc == 0
    assert config["data"]["train"]["data_path"] == "/mnt/efs/data/train.jsonl"
    assert env["CHECKPOINT_MOUNT"] == "/mnt/efs/ckpt/run-1"

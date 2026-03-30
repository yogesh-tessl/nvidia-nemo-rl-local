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

"""Apply overrides to a NeMo RL YAML config and extract mount paths.

Used by Kubeflow pipelines to prepare a config for training.

Usage:
    python3 patronus/scripts/prepare-config.py \
        --config-path /tmp/configs/sft.yaml \
        --output-path /tmp/configs/sft.yaml \
        --env-output /tmp/mount_paths.env \
        --override checkpointing.checkpoint_dir=/mnt/s3/checkpoints/run-1 \
        --override data.train.data_path=/mnt/s3/data/train.jsonl
"""

import argparse
import os
import sys

import yaml


def _deep_get(d: dict, dotted_key: str, default: str = "") -> str:
    """Get a value from a nested dict using a dotted key path."""
    keys = dotted_key.split(".")
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, {})
    return d if isinstance(d, str) else default


def _deep_set(d: dict, dotted_key: str, value: str) -> None:
    """Set a value in a nested dict using a dotted key path, creating intermediate dicts as needed."""
    keys = dotted_key.split(".")
    for key in keys[:-1]:
        if key not in d or not isinstance(d[key], dict):
            d[key] = {}
        d = d[key]
    d[keys[-1]] = value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply overrides to NeMo RL config and extract mount paths"
    )
    parser.add_argument(
        "--config-path", required=True, help="Path to input YAML config file"
    )
    parser.add_argument(
        "--output-path", required=True, help="Path to write prepared config"
    )
    parser.add_argument(
        "--env-output",
        default="/tmp/mount_paths.env",
        help="Path to write mount paths env file",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value using dotted key path (e.g. checkpointing.checkpoint_dir=/mnt/s3/ckpt). "
        "Can be specified multiple times.",
    )
    args = parser.parse_args()

    # Parse overrides early so we fail fast on bad syntax.
    overrides: list[tuple[str, str]] = []
    for ov in args.override:
        if "=" not in ov:
            print(f"ERROR: override must be KEY=VALUE, got: {ov!r}", file=sys.stderr)
            return 1
        key, _, value = ov.partition("=")
        overrides.append((key, value))

    with open(args.config_path) as f:
        raw_text = f.read()

    print("=== Original config ===")
    print(raw_text)
    print("=======================")

    config = yaml.safe_load(raw_text)

    # Apply explicit overrides.
    for key, value in overrides:
        print(f"  override: {key} = {value}")
        _deep_set(config, key, value)

    # Extract key paths from the final config for logging and env output.
    checkpoint_mount = _deep_get(config, "checkpointing.checkpoint_dir")
    log_dir_mount = (
        os.path.dirname(checkpoint_mount) + "/logs" if checkpoint_mount else ""
    )

    print("=== Config paths ===")
    print(
        f"  data.train.data_path:          {_deep_get(config, 'data.train.data_path')}"
    )
    print(
        f"  data.validation.data_path:     {_deep_get(config, 'data.validation.data_path')}"
    )
    print(f"  checkpointing.checkpoint_dir:  {checkpoint_mount}")
    print(f"  logger.log_dir:                {log_dir_mount}")
    print("====================")

    if not checkpoint_mount:
        print(
            "ERROR: checkpointing.checkpoint_dir not found in config", file=sys.stderr
        )
        return 1

    modified = yaml.dump(config, default_flow_style=False, sort_keys=False, width=200)

    with open(args.output_path, "w") as f:
        f.write(modified)

    with open(args.env_output, "w") as f:
        f.write(f"CHECKPOINT_MOUNT={checkpoint_mount}\n")
        f.write(f"LOG_DIR_MOUNT={log_dir_mount}\n")

    print(f"=== Prepared config saved to {args.output_path} ===")
    print(modified)
    print("=== End config ===")
    print(f"Mount paths env saved to {args.env_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

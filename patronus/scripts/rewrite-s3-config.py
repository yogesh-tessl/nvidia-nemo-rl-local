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

"""Rewrite S3 URIs in a NeMo RL YAML config to mount-equivalent local paths.

Used by Kubeflow pipelines where S3 buckets are mounted via Mountpoint for Amazon S3.

Usage:
    python3 patronus/scripts/rewrite-s3-config.py \
        --config-path /tmp/configs/sft.yaml \
        --s3-prefix "s3://rl-platform-datasets/bartek-m/" \
        --mount-prefix "/mnt/s3/" \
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


def _rewrite_s3_strings(obj: object, s3_prefix: str, mount_prefix: str) -> object:
    """Recursively walk a parsed YAML tree and replace S3 prefix in all string values."""
    if isinstance(obj, str):
        return obj.replace(s3_prefix, mount_prefix)
    if isinstance(obj, dict):
        return {k: _rewrite_s3_strings(v, s3_prefix, mount_prefix) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite_s3_strings(item, s3_prefix, mount_prefix) for item in obj]
    return obj


def main() -> int:
    parser = argparse.ArgumentParser(description="Rewrite S3 URIs in NeMo RL config to mount paths")
    parser.add_argument("--config-path", required=True, help="Path to input YAML config file")
    parser.add_argument("--s3-prefix", required=True, help="S3 prefix to replace (e.g. s3://bucket/prefix/)")
    parser.add_argument("--mount-prefix", default="/mnt/s3/", help="Mount prefix to replace with (default: /mnt/s3/)")
    parser.add_argument("--output-path", required=True, help="Path to write rewritten config")
    parser.add_argument("--env-output", default="/tmp/mount_paths.env", help="Path to write mount paths env file")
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

    print("=== Extracted paths (original) ===")
    print(f"  data.train.data_path:          {_deep_get(config, 'data.train.data_path')}")
    print(f"  data.validation.data_path:     {_deep_get(config, 'data.validation.data_path')}")
    print(f"  checkpointing.checkpoint_dir:  {_deep_get(config, 'checkpointing.checkpoint_dir')}")
    print("==================================")

    # Step 1: Rewrite S3 URIs → mount paths across the entire config tree.
    config = _rewrite_s3_strings(config, args.s3_prefix, args.mount_prefix)

    # Step 2: Apply explicit overrides (these take precedence over the S3 rewrite).
    for key, value in overrides:
        print(f"  override: {key} = {value}")
        _deep_set(config, key, value)

    # Extract key paths from the final config for logging and env output.
    checkpoint_mount = _deep_get(config, "checkpointing.checkpoint_dir")
    log_dir_mount = os.path.dirname(checkpoint_mount) + "/logs" if checkpoint_mount else ""

    print("=== Extracted paths (transformed) ===")
    print(f"  data.train.data_path:          {_deep_get(config, 'data.train.data_path')}")
    print(f"  data.validation.data_path:     {_deep_get(config, 'data.validation.data_path')}")
    print(f"  checkpointing.checkpoint_dir:  {checkpoint_mount}")
    print(f"  logger.log_dir:                {log_dir_mount}")
    print("=====================================")

    if not checkpoint_mount:
        print("ERROR: checkpointing.checkpoint_dir not found in config", file=sys.stderr)
        return 1
    elif args.mount_prefix not in checkpoint_mount:
        print(
            f"WARNING: checkpoint_dir '{checkpoint_mount}' is not under the mount prefix — "
            "it won't write through the mount",
            file=sys.stderr,
        )

    modified = yaml.dump(config, default_flow_style=False, sort_keys=False, width=200)

    with open(args.output_path, "w") as f:
        f.write(modified)

    with open(args.env_output, "w") as f:
        f.write(f"CHECKPOINT_MOUNT={checkpoint_mount}\n")
        f.write(f"LOG_DIR_MOUNT={log_dir_mount}\n")

    print(f"=== Rewritten config saved to {args.output_path} ===")
    print(modified)
    print("=== End config ===")
    print(f"Mount paths env saved to {args.env_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
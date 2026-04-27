#!/usr/bin/env python3
"""Build SFT training data from gpt-4o teacher traces WITH complete tool calls.

Reads response.output from rollout JSONL which has interleaved:
  - function_call items (assistant tool calls)
  - function_call_output items (tool responses)
  - message items (user/assistant text)

Converts to OpenAI messages format with tool_calls for Qwen3 chat template.
"""

import json
import argparse
from pathlib import Path
from collections import Counter


def convert_tools_to_openai_format(tools: list[dict]) -> list[dict]:
    """Convert Responses API tool format to OpenAI function calling format."""
    openai_tools = []
    for tool in tools:
        if tool.get("type") == "function":
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {}),
                }
            })
        else:
            # Already in OpenAI format or other type
            openai_tools.append(tool)
    return openai_tools


def convert_rollout_to_messages(rollout: dict) -> dict | None:
    """Convert a single rollout to OpenAI messages format with tool calls.

    Returns dict with 'messages' and 'tools' keys, or None if conversion fails.
    """
    rcp = rollout.get("responses_create_params", {})
    response = rollout.get("response", {})
    output = response.get("output", [])

    if not output:
        return None

    # Extract system prompt from input
    inp = rcp.get("input", [])
    system_content = ""
    first_user_msg = ""

    for item in inp:
        if isinstance(item, dict):
            role = item.get("role", "")
            content = item.get("content", "")
            if role in ("developer", "system"):
                system_content = content
            elif role == "user":
                first_user_msg = content

    # Extract tools
    raw_tools = rcp.get("tools", [])
    openai_tools = convert_tools_to_openai_format(raw_tools)

    # Build messages
    messages = []

    # System message (without tool definitions — those go in 'tools' field
    # and the tokenizer's chat template will inject them)
    if system_content:
        messages.append({"role": "system", "content": system_content})

    # First user message (from input, not in response.output)
    if first_user_msg:
        messages.append({"role": "user", "content": first_user_msg})

    # Process response.output — interleaved function_call, function_call_output, message
    # We need to batch consecutive function_calls into a single assistant message with tool_calls
    pending_tool_calls = []

    for item in output:
        item_type = item.get("type", "")

        if item_type == "function_call":
            # Parse arguments — may be string or dict
            args = item.get("arguments", "{}")
            if isinstance(args, str):
                args_str = args
            else:
                args_str = json.dumps(args)

            pending_tool_calls.append({
                "id": item.get("call_id", item.get("id", f"call_{len(pending_tool_calls)}")),
                "type": "function",
                "function": {
                    "name": item["name"],
                    "arguments": args_str,
                }
            })

        elif item_type == "function_call_output":
            # If we have pending tool calls, flush them as an assistant message first
            if pending_tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": pending_tool_calls,
                })
                pending_tool_calls = []

            # Add tool response
            tool_output = item.get("output", "")
            call_id = item.get("call_id", item.get("id", ""))
            messages.append({
                "role": "tool",
                "content": tool_output if isinstance(tool_output, str) else json.dumps(tool_output),
                "tool_call_id": call_id,
            })

        elif item_type == "message":
            # Flush any pending tool calls first
            if pending_tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": pending_tool_calls,
                })
                pending_tool_calls = []

            role = item.get("role", "assistant")
            content = item.get("content", "")

            # Content can be string or list of content blocks
            if isinstance(content, list):
                # Extract text from content blocks
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        text_parts.append(block.get("text", ""))
                    elif isinstance(block, str):
                        text_parts.append(block)
                content = "\n".join(text_parts)

            if content:
                messages.append({"role": role, "content": content})

    # Flush any remaining pending tool calls
    if pending_tool_calls:
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": pending_tool_calls,
        })

    # Validate: must have at least system + user + assistant
    roles = [m["role"] for m in messages]
    if "assistant" not in roles:
        return None

    return {
        "messages": messages,
        "tools": openai_tools,
    }


def main():
    parser = argparse.ArgumentParser(description="Build SFT data with tool calls from teacher traces")
    parser.add_argument("--input", required=True, help="Input JSONL with teacher rollouts")
    parser.add_argument("--output", required=True, help="Output JSONL for SFT training")
    parser.add_argument("--min-reward", type=float, default=1.0, help="Minimum reward_avg threshold")
    parser.add_argument("--max-near-perfect", type=int, default=25, help="Max near-perfect (< 1.0) traces to include")
    parser.add_argument("--near-perfect-min", type=float, default=0.9, help="Min reward for near-perfect traces")
    args = parser.parse_args()

    # Load rollouts
    rollouts = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rollouts.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(rollouts)} rollouts")

    # Separate perfect and near-perfect
    perfect = [r for r in rollouts if r.get("reward_avg", 0) >= args.min_reward]
    near_perfect = [r for r in rollouts
                    if args.near_perfect_min <= r.get("reward_avg", 0) < args.min_reward]

    print(f"Perfect (reward >= {args.min_reward}): {len(perfect)}")
    print(f"Near-perfect ({args.near_perfect_min} <= reward < {args.min_reward}): {len(near_perfect)}")

    # Select traces
    selected = perfect.copy()

    # Subsample near-perfect
    if len(near_perfect) > args.max_near_perfect:
        # Sort by reward descending, take top N
        near_perfect.sort(key=lambda r: r.get("reward_avg", 0), reverse=True)
        near_perfect = near_perfect[:args.max_near_perfect]
    selected.extend(near_perfect)

    print(f"Selected {len(selected)} traces for SFT")

    # Convert to messages format
    converted = []
    failed = 0
    stats = Counter()

    for rollout in selected:
        result = convert_rollout_to_messages(rollout)
        if result is None:
            failed += 1
            continue

        msgs = result["messages"]
        n_tool_calls = sum(1 for m in msgs if m.get("tool_calls"))
        n_tool_responses = sum(1 for m in msgs if m["role"] == "tool")
        n_assistant = sum(1 for m in msgs if m["role"] == "assistant")

        stats["total_tool_call_msgs"] += n_tool_calls
        stats["total_tool_responses"] += n_tool_responses
        stats["total_assistant_msgs"] += n_assistant
        stats["total_messages"] += len(msgs)

        converted.append(result)

    print(f"\nConverted: {len(converted)}, Failed: {failed}")
    print(f"Stats across all traces:")
    print(f"  Total messages: {stats['total_messages']}")
    print(f"  Assistant messages (with tool_calls): {stats['total_tool_call_msgs']}")
    print(f"  Tool responses: {stats['total_tool_responses']}")
    print(f"  Assistant messages (total): {stats['total_assistant_msgs']}")
    print(f"  Avg messages per trace: {stats['total_messages'] / len(converted):.1f}")
    print(f"  Avg tool calls per trace: {stats['total_tool_call_msgs'] / len(converted):.1f}")

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for item in converted:
            f.write(json.dumps(item) + "\n")

    print(f"\nWrote {len(converted)} traces to {output_path}")

    # Show a sample
    if converted:
        sample = converted[0]
        print(f"\n--- Sample trace (first) ---")
        print(f"Tools: {len(sample['tools'])} definitions")
        for i, msg in enumerate(sample["messages"]):
            role = msg["role"]
            tc = msg.get("tool_calls")
            content = msg.get("content", "")
            if tc:
                names = [t["function"]["name"] for t in tc]
                print(f"  [{i}] {role}: tool_calls={names}")
            elif role == "tool":
                print(f"  [{i}] {role}: call_id={msg.get('tool_call_id', '?')}, output_len={len(content)}")
            else:
                preview = content[:80] if content else "(none)"
                print(f"  [{i}] {role}: {preview}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bake tool definitions into system message using Qwen3 chat template.

This avoids the HF datasets bug where nested tool parameter schemas get corrupted
(null values added for missing keys across all tools).

The approach: apply_chat_template to just [system_msg] with tools, extract the
rendered system text (which includes tool definitions), then replace the system
message with the rendered version and remove the tools field.
"""

import json
import sys
from transformers import AutoTokenizer


def bake_tools(input_path: str, output_path: str, model_name: str = "Qwen/Qwen3-4B-Instruct-2507"):
    tok = AutoTokenizer.from_pretrained(model_name)

    with open(input_path) as f:
        traces = [json.loads(line) for line in f if line.strip()]

    output_traces = []
    for i, trace in enumerate(traces):
        msgs = trace["messages"]
        tools = trace.get("tools", [])

        if not tools:
            # No tools to bake in
            output_traces.append({"messages": msgs})
            continue

        # Apply chat template to just the system message with tools
        system_msg = msgs[0]
        assert system_msg["role"] == "system", f"Trace {i}: first message is {system_msg['role']}, expected system"

        rendered = tok.apply_chat_template(
            [system_msg],
            tools=tools,
            tokenize=False,
        )

        # Extract the content between <|im_start|>system\n and <|im_end|>
        start_marker = "<|im_start|>system\n"
        end_marker = "<|im_end|>"

        start_idx = rendered.find(start_marker)
        end_idx = rendered.rfind(end_marker)

        if start_idx >= 0 and end_idx > start_idx:
            baked_content = rendered[start_idx + len(start_marker):end_idx]
        else:
            # Fallback: just use the rendered text
            baked_content = rendered

        # Replace system message with baked version, remove tools
        new_msgs = [{"role": "system", "content": baked_content}] + msgs[1:]

        # Clean up messages: remove None content, keep only needed keys
        clean_msgs = []
        for msg in new_msgs:
            clean_msg = {"role": msg["role"]}

            content = msg.get("content")
            tool_calls = msg.get("tool_calls")
            tool_call_id = msg.get("tool_call_id")

            if content is not None:
                clean_msg["content"] = content
            elif tool_calls:
                clean_msg["content"] = None  # OpenAI format: content=None when tool_calls present

            if tool_calls:
                clean_msg["tool_calls"] = tool_calls

            if tool_call_id:
                clean_msg["tool_call_id"] = tool_call_id

            clean_msgs.append(clean_msg)

        output_traces.append({"messages": clean_msgs})

    # Verify token counts
    token_counts = []
    for trace in output_traces:
        text = tok.apply_chat_template(trace["messages"], tokenize=False)
        tokens = tok.encode(text)
        token_counts.append(len(tokens))

    print(f"Processed {len(output_traces)} traces")
    print(f"Token counts: min={min(token_counts)}, max={max(token_counts)}, mean={sum(token_counts)/len(token_counts):.0f}")
    print(f"Exceeding 16384: {sum(1 for c in token_counts if c > 16384)}")
    print(f"Exceeding 20480: {sum(1 for c in token_counts if c > 20480)}")

    with open(output_path, "w") as f:
        for trace in output_traces:
            f.write(json.dumps(trace) + "\n")

    print(f"Wrote to {output_path}")


if __name__ == "__main__":
    bake_tools(
        "patronus/scripts/envs/dialog/data/sft_teacher_with_tools.jsonl",
        "patronus/scripts/envs/dialog/data/sft_teacher_baked.jsonl",
    )

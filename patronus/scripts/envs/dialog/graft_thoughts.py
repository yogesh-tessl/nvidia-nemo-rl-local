#!/usr/bin/env python3
"""Graft <think> reasoning blocks onto existing perfect traces.

For each assistant turn k in a trace, sends turns [0..k-1] (system + history)
plus the actual action at turn k to gpt-4.1, asking it to generate reasoning
that explains WHY this action was chosen. The grafting model only sees context
available at decision time — no future turns.

Output: Same traces but with <think>...</think> prepended to each assistant turn.
"""

import json
import argparse
import asyncio
from pathlib import Path
from openai import AsyncOpenAI


GRAFT_SYSTEM_PROMPT = """You are an expert at explaining the reasoning behind tool-calling decisions in multi-turn dialog systems.

Given:
1. A system prompt (with policy and tool definitions)
2. The conversation history up to the current turn
3. The action the assistant is about to take (tool call or text response)

Generate a concise chain-of-thought explaining WHY this specific action is the right choice at this point. Focus on:
- Why this particular tool (not another) is appropriate given the conversation state
- Why these specific argument values are correct (especially status fields, IDs, types)
- What database state changes this action will cause
- What policy rules motivate this action (e.g., "must verify identity before account actions")

Keep reasoning concise (2-5 sentences). Do NOT repeat the action itself — just explain the reasoning.
Output ONLY the reasoning text, no tags or formatting."""


async def graft_single_turn(
    client: AsyncOpenAI,
    system_content: str,
    history_before: list[dict],
    action: dict,
    model: str = "gpt-4.1",
) -> str:
    """Generate reasoning for a single assistant turn."""

    # Build the context: what did the assistant see before acting?
    context_msgs = []
    for msg in history_before:
        role = msg["role"]
        content = msg.get("content", "")
        if role == "system":
            continue  # system prompt goes separately
        if content:
            context_msgs.append(f"{role.upper()}: {content[:500]}")
        tc = msg.get("tool_calls")
        if tc:
            names = [c["function"]["name"] for c in tc]
            context_msgs.append(f"ASSISTANT [tool calls]: {names}")
        tcid = msg.get("tool_call_id")
        if role == "tool" and tcid:
            context_msgs.append(f"TOOL RESPONSE (call_id={tcid[:20]}): {content[:200]}")

    # Describe the action being taken
    tc = action.get("tool_calls")
    content = action.get("content")
    if tc:
        action_desc = "Tool call(s): " + ", ".join(
            f'{c["function"]["name"]}({c["function"]["arguments"][:100]})'
            for c in tc
        )
    elif content:
        action_desc = f"Text response: {content[:300]}"
    else:
        action_desc = "Empty response"

    prompt = f"""System prompt summary: The assistant follows a detailed policy for handling customer/guest requests. It has access to {system_content.count('"name":')} tools.

Conversation history (up to current turn):
{chr(10).join(context_msgs[-10:])}

The assistant's next action:
{action_desc}

Explain the reasoning behind this action (2-5 sentences):"""

    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": GRAFT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=300,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"Reasoning unavailable: {e}"


async def graft_trace(
    client: AsyncOpenAI,
    trace: dict,
    model: str = "gpt-4.1",
) -> dict:
    """Graft <think> blocks onto all assistant turns in a trace."""

    messages = trace["messages"]
    system_content = messages[0]["content"] if messages[0]["role"] == "system" else ""

    new_messages = []
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant":
            # Get history before this turn (only what assistant could see)
            history_before = messages[:i]

            # Generate reasoning
            reasoning = await graft_single_turn(
                client, system_content, history_before, msg, model
            )

            # Prepend <think> block to the message
            new_msg = msg.copy()
            tc = msg.get("tool_calls")
            content = msg.get("content")

            if tc:
                # Tool call message: content was None, now add thinking
                new_msg["content"] = f"<think>\n{reasoning}\n</think>"
            elif content:
                # Text message: prepend thinking to content
                new_msg["content"] = f"<think>\n{reasoning}\n</think>\n{content}"

            new_messages.append(new_msg)
        else:
            new_messages.append(msg.copy())

    return {"messages": new_messages}


async def main():
    parser = argparse.ArgumentParser(description="Graft thinking onto perfect traces")
    parser.add_argument("--input", required=True, help="Input JSONL (perfect traces)")
    parser.add_argument("--output", required=True, help="Output JSONL (with thinking)")
    parser.add_argument("--model", default="gpt-4.1", help="Grafting model")
    parser.add_argument("--max-traces", type=int, default=None, help="Limit traces to process")
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent API calls")
    args = parser.parse_args()

    with open(args.input) as f:
        traces = [json.loads(line) for line in f if line.strip()]

    if args.max_traces:
        traces = traces[: args.max_traces]

    print(f"Grafting thoughts onto {len(traces)} traces using {args.model}...")

    import os
    client = AsyncOpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", "<OPENAI_KEY>")
    )

    # Process with bounded concurrency
    semaphore = asyncio.Semaphore(args.concurrency)

    async def process_one(idx, trace):
        async with semaphore:
            result = await graft_trace(client, trace, args.model)
            n_thinks = sum(1 for m in result["messages"] if "<think>" in (m.get("content") or ""))
            print(f"  Trace {idx + 1}/{len(traces)}: {n_thinks} thinking blocks grafted")
            return result

    tasks = [process_one(i, t) for i, t in enumerate(traces)]
    results = await asyncio.gather(*tasks)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    # Stats
    total_thinks = sum(
        sum(1 for m in r["messages"] if "<think>" in (m.get("content") or ""))
        for r in results
    )
    print(f"\nDone! {len(results)} traces, {total_thinks} thinking blocks total")
    print(f"Written to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())

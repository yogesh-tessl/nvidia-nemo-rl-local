# SFT Data Formats and Input Analysis

> **Summary:** NeMo RL SFT supports three data formats: OpenAI chat (recommended for multi-turn/tool-calling), ResponseDataset (simple I/O pairs), and built-in HF datasets. Format decision: multi-turn or tools → `openai_format`; simple pairs → `ResponseDataset`.

**Related documents:**
- [SFT Pipeline Architecture](sft-pipeline.md) -- how data flows through the pipeline
- [SFT Examples](sft-examples.md) -- running examples with specific datasets
- [SFT Parameters](sft-parameters.md) -- dataset configuration parameters

---

## Supported Dataset Formats

| Format | `dataset_name` | Source | Key Fields |
|--------|---------------|--------|------------|
| OpenAI chat | `openai_format` | Local JSONL | `messages`, `tools` (optional) |
| Input/Output pairs | `ResponseDataset` | Local JSONL or HuggingFace | `input`, `output` |
| Built-in HF datasets | `squad`, `OpenMathInstruct-2`, etc. | HuggingFace Hub | Auto-formatted |

---

## OpenAI Format

Each JSONL line must have a `messages` array. The **last message must have `role: "assistant"`**.

### Examples

```json
// Minimal
{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}]}

// With system prompt
{"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}]}

// With tool calls
{"messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What's the weather?"},
    {"role": "assistant", "content": "Let me check.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22C"},
    {"role": "assistant", "content": "It's sunny and 22C in Paris!"}
  ],
  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}
```

```yaml
data:
  train:
    dataset_name: openai_format
    data_path: path/to/train.jsonl
    chat_key: messages
    tool_key: tools
    use_preserving_dataset: true  # Required for heterogeneous tool schemas
```

---

## ResponseDataset Format

```json
{"input": "What is 2+2?", "output": "4"}
// Or with pre-built messages (skips reformatting):
{"messages": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}]}
```

```yaml
data:
  train:
    dataset_name: ResponseDataset
    data_path: path/to/train.jsonl
    input_key: input
    output_key: output
```

---

## How Tools Affect Training

1. Tool definitions passed to `tokenizer.apply_chat_template(messages, tools=tools)` — rendered as model-specific special tokens
2. **Loss masking:** `assistant` tokens (including `tool_calls` JSON) → loss=1; `tool`/`system`/`user` → loss=0
3. The model learns to generate tool calls and reason from results, but does NOT learn to generate tool response content

---

## Fields Used vs Ignored (Wordle model_dump Data)

| Field | Used by SFT? | Notes |
|-------|:---:|---------|
| `messages` | Yes | Full conversation — tokenized and trained on |
| `tools` | Yes | Function schemas — rendered into chat template |
| `session_id`, `attempt_id`, `prompt`, `completion`, `cutoff_messages` | No | Metadata |
| `gym_name`, `gym_domain`, `gym_framework`, `model_id`, `agent_type`, `final_score` | No | Metadata |

Only `messages` (via `chat_key`) and `tools` (via `tool_key`) are consumed. All other fields are ignored.

---

## `use_preserving_dataset` Caveat

| Mode | How | Pros | Cons |
|------|-----|------|------|
| `false` (default) | HuggingFace `load_dataset("json")` | Standard, works with multi-dataset | Corrupts heterogeneous schemas (adds `null`) |
| `true` | Direct JSON line-by-line (`PreservingDataset`) | Preserves exact structure | Incompatible with `concatenate_datasets` (single dataset only) |

**Recommendation:** Tool-calling data with heterogeneous schemas → `true` with single dataset. Simple text → `false`.

---

## Validation Rules

| Rule | On Violation |
|------|-------------|
| Last message must be `role: "assistant"` | `AssertionError` at load |
| Sequence > `max_input_seq_length` | Truncated, `loss_multiplier=0` (silently skipped) |
| `use_preserving_dataset: false` + heterogeneous tools | Data corruption (HuggingFace injects `None`) |
| Missing `messages` key (openai_format) | `KeyError` at load |
| `tool_calls.arguments` must be JSON string | Not a dict |

Extra fields in JSONL are ignored — only `chat_key`, `tool_key`, `input_key`, `output_key` are read.

---

## Minimal Dataset Configs

### Option A: Simple I/O (`ResponseDataset`)

```yaml
data:
  train: { dataset_name: ResponseDataset, data_path: /path/to/train.jsonl, input_key: input, output_key: output }
  validation: { dataset_name: ResponseDataset, data_path: /path/to/val.jsonl, input_key: input, output_key: output }
  default: { processor: sft_processor }
```

### Option B: OpenAI Chat

```yaml
data:
  train: { dataset_name: openai_format, data_path: /path/to/train.jsonl }
  validation: { dataset_name: openai_format, data_path: /path/to/val.jsonl }
  default: { processor: sft_processor }
```

### Option C: With Tool Calls

```yaml
data:
  train: { dataset_name: openai_format, data_path: /path/to/train.jsonl, chat_key: messages, tool_key: tools, use_preserving_dataset: true }
  validation: { dataset_name: openai_format, data_path: /path/to/val.jsonl, chat_key: messages, tool_key: tools, use_preserving_dataset: true }
  default: { processor: sft_processor }
```

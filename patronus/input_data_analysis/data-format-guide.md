# NeMo RL Input Data Format Guide: Multi-Turn Tool-Calling

This guide documents the exact data formats used by NeMo RL's SFT and GRPO algorithms, with emphasis on multi-turn conversations with tool calls. All findings are derived from code analysis of the NeMo RL codebase.

## Overview

NeMo RL uses **JSONL** (JSON Lines) as the primary data format -- one JSON object per line.

### Two OpenAI API Formats (Important Disambiguation)

OpenAI has **two different API formats** for tool-calling conversations. NeMo RL uses both, in different contexts:

| API Format | Used By | Messages Key | Tool Definitions | Tool Calls in Response | NeMo RL Class |
|------------|---------|-------------|-----------------|----------------------|---------------|
| **Chat Completion API** | SFT, standard GRPO | `messages` | `{"type": "function", "function": {"name": ...}}` | `{"role": "assistant", "tool_calls": [{"function": {"name": ..., "arguments": ...}}]}` | `OpenAIFormatDataset` |
| **Responses API** | NeMo Gym GRPO | `input` | `{"type": "function", "name": ...}` | `{"type": "function_call", "name": ..., "arguments": ...}` | `NemoGymDataset` |

These formats are **NOT interchangeable**. Throughout this document:
- **"Chat Completion API format"** = the `messages` + `tools` format used by SFT and the `OpenAIFormatDataset` class (NeMo RL config: `dataset_name: openai_format`)
- **"Responses API format"** = the `responses_create_params.input` + `responses_create_params.tools` format used by NeMo Gym

The NeMo RL class name `OpenAIFormatDataset` and config value `dataset_name: openai_format` refer specifically to the **Chat Completion API format**, not the Responses API format.

### Tool-Calling Support Matrix

Not all formats support tool calls. This table summarizes which do and which don't:

| Format | Algorithm | Dataset Class | Tool Calling | Multi-Turn | Example File |
|--------|-----------|---------------|:------------:|:----------:|-------------|
| **Chat Completion API Format** | SFT | `OpenAIFormatDataset` | **Yes** | **Yes** | `sft-multi-turn-with-tools.jsonl` |
| **SFT from NeMo Gym rollouts** | SFT | `OpenAIFormatDataset` | **Yes** | **Yes** | `sft-from-nemo-gym-rollouts.jsonl` |
| **ResponseDataset (input/output)** | SFT / GRPO | `ResponseDataset` | No | No | `sft-response-dataset.jsonl` |
| **ResponseDataset (messages passthrough)** | SFT | `ResponseDataset` | Partial* | **Yes** | `sft-response-dataset-messages.jsonl` |
| **General Conversations** | SFT (multimodal) | `GeneralConversationsJsonlDataset` | No | **Yes** | `sft-general-conversations.jsonl` |
| **Standard GRPO** | GRPO | `ResponseDataset` | No | No | `grpo-prompt-only.jsonl` |
| **GRPO with Chat Completion API Format** | GRPO | `ResponseDataset` / `OpenAIFormatDataset` | **Yes** (in data) | **Yes** | `grpo-chat-completion-format.jsonl` |
| **NeMo Gym GRPO (Responses API)** | GRPO | `NemoGymDataset` | **Yes** (runtime) | **Yes** (runtime) | `grpo-nemo-gym.jsonl` |
| **Game GRPO** | GRPO | `IterableDataset` (Python) | N/A | **Yes** (runtime) | *(programmatic)* |
| **Built-in HF datasets** | GRPO | various | No | No | *(from HuggingFace)* |

\* **Partial**: `ResponseDataset` with a pre-existing `messages` column passes through tool_calls in messages, but has no `tool_key` parameter, so tool definitions are NOT passed to `apply_chat_template()`. Some models may still work without explicit tool definitions, but the behavior is model-dependent and not recommended. Use `OpenAIFormatDataset` for proper tool-calling support.

---

## SFT Data Formats

SFT accepts three dataset formats, each loaded by a different dataset class. All ultimately produce the same internal `DatumSpec` representation with tokenized `message_log`.

### Format 1: Chat Completion API Format (`openai_format`) -- RECOMMENDED FOR TOOL CALLING

**Example file**: `sft-multi-turn-with-tools.jsonl`
**Dataset class**: `OpenAIFormatDataset` (`nemo_rl/data/datasets/response_datasets/oai_format_dataset.py`)
**Processor**: `sft_processor`
**Tool calling**: **Yes** -- full support for tool definitions, tool calls, and tool responses

This is the **only SFT format with full tool-calling support**. Tools are passed to `tokenizer.apply_chat_template(tools=...)` so the model learns the tool schema in its native chat template format.

#### Structure

Each JSONL line contains the **full conversation** including all assistant responses, tool calls, and tool results:

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Check order ORD-123"},
    {"role": "assistant", "content": null, "tool_calls": [
      {"id": "call_001", "type": "function", "function": {"name": "lookup_order", "arguments": "{\"order_id\": \"ORD-123\"}"}}
    ]},
    {"role": "tool", "tool_call_id": "call_001", "content": "{\"status\": \"shipped\"}"},
    {"role": "assistant", "content": "Your order has been shipped!"}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "lookup_order",
        "description": "Look up an order by its ID.",
        "parameters": {
          "type": "object",
          "properties": {"order_id": {"type": "string"}},
          "required": ["order_id"],
          "additionalProperties": false
        }
      }
    }
  ]
}
```

#### Rules

- **Last message MUST be `role: "assistant"`** -- enforced at `oai_format_dataset.py:193`
- **`arguments` must be a JSON-encoded string**, not a raw object: `"{\"key\": \"value\"}"`
- Assistant messages with `tool_calls` can have `"content": null`
- Each `tool_calls[].id` must be unique; tool responses reference it via `tool_call_id`
- `tools` array is at the **document level**, not inside messages
- For heterogeneous tool schemas (different tools have different argument structures), set `use_preserving_dataset: true` in config

#### Loss Masking

SFT trains **only on assistant tokens** (including the serialized tool_calls JSON). System, user, and tool messages are masked (loss = 0). This is handled by `add_loss_mask_to_message_log()` in `nemo_rl/data/llm_message_utils.py:144`.

#### Configuration

```yaml
data:
  max_input_seq_length: 4096
  add_bos: true
  add_eos: true
  add_generation_prompt: false
  shuffle: true
  num_workers: 1
  train:
    dataset_name: openai_format
    data_path: /path/to/sft-multi-turn-with-tools.jsonl
    # OpenAI format options:
    # chat_key: "messages"              # Key for messages array (default)
    # tool_key: "tools"                 # Key for tools array (default)
    # use_preserving_dataset: true      # Required for heterogeneous tool schemas
    # system_key: null                  # Optional key for system prompt in data
    # system_prompt: null               # Optional default system prompt
  default:
    processor: "sft_processor"
```

Reference: `examples/configs/sft.yaml:228-235`

---

### Format 2: ResponseDataset (Simple Input/Output) -- NO TOOL CALLING

**Example file**: `sft-response-dataset.jsonl`
**Dataset class**: `ResponseDataset` (`nemo_rl/data/datasets/response_datasets/response_dataset.py`)
**Processor**: `sft_processor`
**Tool calling**: **No** -- always produces a single user->assistant turn

The simplest SFT format. Each line is an input/output pair that gets internally converted to a 2-message conversation (`response_dataset.py:78-85`):

```python
# Internal conversion:
{"messages": [{"role": "user", "content": data[input_key]}, {"role": "assistant", "content": data[output_key]}]}
```

#### Structure

```json
{"input": "What are the three laws of thermodynamics?", "output": "The three laws are:\n1. Energy cannot be created or destroyed...\n2. Entropy always increases...\n3. Absolute zero cannot be reached..."}
```

The keys are configurable via `input_key` / `output_key`. No tool calls, no multi-turn, no system messages.

#### Configuration

```yaml
data:
  max_input_seq_length: 2048
  add_bos: true
  add_eos: true
  add_generation_prompt: false
  shuffle: true
  train:
    data_path: /path/to/sft-response-dataset.jsonl
  default:
    dataset_name: ResponseDataset
    input_key: input        # default
    output_key: output      # default
    processor: "sft_processor"
```

#### Messages Passthrough Mode

`ResponseDataset` has a special path: if the data already has a `messages` column, it skips the input/output conversion and passes through as-is (`response_dataset.py:64-72`). This allows multi-turn conversations:

**Example file**: `sft-response-dataset-messages.jsonl`

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "How do I reverse a linked list?"},
  {"role": "assistant", "content": "Here's the iterative approach..."},
  {"role": "user", "content": "What about recursive?"},
  {"role": "assistant", "content": "Here's the recursive version..."}
]}
```

**Important limitation**: Even in passthrough mode, `ResponseDataset` has **no `tool_key` parameter**. Tool calls can appear in messages (the tokenizer will process them), but tool definitions will NOT be passed to `apply_chat_template(tools=...)`. This means the model won't see tool schemas in whatever format its chat template uses. **Use `OpenAIFormatDataset` for tool-calling data.**

---

### Format 3: General Conversations (`general-conversation-jsonl`) -- NO TOOL CALLING

**Example file**: `sft-general-conversations.jsonl`
**Dataset class**: `GeneralConversationsJsonlDataset` (`nemo_rl/data/datasets/response_datasets/general_conversations_dataset.py`)
**Processor**: `sft_processor`
**Tool calling**: **No** -- supports text and media only (images, audio, video)

This format uses a ShareGPT-like schema with `conversations` array and `from`/`value` keys. It's designed primarily for **multimodal** SFT with interleaved media tags.

#### Structure

**Text-only conversation:**
```json
{
  "conversations": [
    {"from": "human", "value": "What is RLHF?"},
    {"from": "gpt", "value": "RLHF is Reinforcement Learning from Human Feedback..."},
    {"from": "human", "value": "How does GRPO differ?"},
    {"from": "gpt", "value": "GRPO simplifies the RL stage by removing the critic network..."}
  ]
}
```

**Multimodal conversation with images:**
```json
{
  "image": ["diagram_attention.png"],
  "conversations": [
    {"from": "human", "value": "Look at this diagram: <image>\nWhat do Q, K, V represent?"},
    {"from": "gpt", "value": "Q is Query, K is Key, V is Value. The attention score is computed as..."}
  ]
}
```

#### Role Mapping

The `from` field is mapped to standard roles (`general_conversations_dataset.py:27-31`):

| `from` value | Mapped role |
|-------------|-------------|
| `human` | `user` |
| `gpt` | `assistant` |
| `agent` | `assistant` |
| `user` | `user` (no mapping needed) |
| `assistant` | `assistant` (no mapping needed) |

#### Media Tags

Supports interleaved media objects referenced by tags in conversation text:

| Tag | Media Type |
|-----|-----------|
| `<image>` | Image file |
| `<video>` | Video file |
| `<sound>` | Audio file |

Media files are listed in top-level arrays (e.g., `"image": ["file1.jpg", "file2.jpg"]`) and referenced sequentially by tags in the conversation text. An optional `media_data_dir` config specifies the directory containing media files.

#### Configuration

```yaml
data:
  max_input_seq_length: 4096
  add_bos: true
  add_eos: true
  add_generation_prompt: false
  shuffle: true
  train:
    data_path: /path/to/sft-general-conversations.jsonl
  default:
    dataset_name: general-conversation-jsonl
    processor: "sft_processor"
    # media_data_dir: /path/to/media/files  # Optional, for multimodal
```

---

### Format 4: Built-in HuggingFace Datasets -- NO TOOL CALLING

NeMo RL ships with 13+ built-in dataset loaders that download from HuggingFace and convert to the internal format. These are mostly for GRPO (math, QA) but can be used for SFT by setting `processor: "sft_processor"`.

**Available built-in datasets:**

| `dataset_name` | Dataset | Typical Use |
|----------------|---------|-------------|
| `OpenMathInstruct-2` | nvidia/OpenMathInstruct-2 | Math GRPO |
| `gsm8k` | GSM8K | Math GRPO |
| `AIME2024` | AIME 2024 | Math GRPO |
| `DeepScaler` | DeepScaler | Math GRPO |
| `DAPOMath17K` | DAPO Math 17K | Math GRPO |
| `open_assistant` | OpenAssistant | Conversational SFT |
| `tulu3_sft_mixture` | Tulu3 SFT Mixture | SFT |
| `HelpSteer3` | HelpSteer3 | Preference/SFT |
| `squad` | SQuAD | QA |
| `clevr-cogent` | CLEVR-CoGenT | VLM |
| `geometry3k` | Geometry3K | VLM |
| `refcoco` | RefCOCO | VLM |
| `daily-omni` | DailyOmni | Multimodal |

None of these built-in datasets include tool calls. They each have a custom loader class that converts the HuggingFace data to the internal `messages` format.

---

## GRPO Data Formats

### Format 5: Standard GRPO (ResponseDataset) -- NO TOOL CALLING IN DATA

**Example file**: `grpo-prompt-only.jsonl`
**Dataset class**: `ResponseDataset` (`nemo_rl/data/datasets/response_datasets/response_dataset.py`)
**Processor**: `math_hf_data_processor` or other task-specific processors
**Tool calling**: **No** -- tools are defined in the environment, not in data

Each JSONL line contains an **input/output pair**. The model receives the input as a prompt, generates its own completions during rollouts, and the environment scores the output:

```json
{"input": "What is the capital of France?", "output": "Paris"}
```

#### How It Works

1. The `input` is tokenized and used as the prompt for generation
2. The model generates `num_generations_per_prompt` completions
3. Each completion is scored by an **environment** (e.g., math verifier, reward model)
4. The `output` field provides ground truth for the environment's reward function (stored in `extra_env_info`)
5. GRPO computes group-relative advantages and trains the policy

#### Configuration

```yaml
data:
  max_input_seq_length: 512
  shuffle: true
  num_workers: 1
  train:
    dataset_name: OpenMathInstruct-2    # HuggingFace dataset name
    # OR for local JSONL:
    # data_path: /path/to/grpo-prompt-only.jsonl
    # input_key: input
    split_validation_size: 0.05
    seed: 42
  default:
    dataset_name: ResponseDataset
    input_key: input
    output_key: output
    processor: "math_hf_data_processor"
    env_name: "math"

env:
  math:
    env_name: math
    # environment-specific config...
```

Reference: `examples/configs/grpo_math_1B.yaml:303-345`

---

### Format 5b: GRPO with Chat Completion API Format (Patronus Convention) -- TOOL CALLS IN DATA

**Example file**: `grpo-chat-completion-format.jsonl`
**Dataset class**: `ResponseDataset` in messages passthrough mode, or `OpenAIFormatDataset`
**Tool calling**: **Yes** -- full tool-calling trajectories stored alongside prompt

This format is used by the Patronus data pipeline (see `patronus/scripts/algorithms/sft/data/landing/wordle_10_examples/algorithm=grpo/`). It stores the **full trajectory including tool calls** alongside the prompt, using extra fields to separate them:

```json
{
  "messages": [...full conversation ending with assistant...],
  "prompt": [...system + user messages only...],
  "completion": [...assistant's final text response only...],
  "cutoff_messages": [...all tool-call interactions cut from prompt...],
  "tools": [...tool definitions...],
  "task_name": "customer-service-01",
  "final_score": 0.85
}
```

#### Key Fields

| Field | Purpose |
|-------|---------|
| `messages` | Full conversation (system + user + tool interactions + final assistant). Used by SFT if this data is also used for SFT. |
| `prompt` | Just the initial prompt (system + user). What the model sees at generation time. |
| `completion` | Just the final assistant text response (no tool calls). |
| `cutoff_messages` | The tool-calling interactions that were "cut off" from the prompt -- i.e., everything between the initial prompt and the final response. |
| `tools` | Tool definitions in Chat Completion API format. |
| `task_name` | Task identifier for the processor registry. |
| `final_score` | Reward/score from the original trajectory (informational). |

#### How It Differs from Standard GRPO

Standard GRPO (`ResponseDataset` with `input`/`output`) has no concept of tool calls in the data at all. This format preserves the full tool-calling trajectory so the same data can be used for both:
- **GRPO**: Load via `ResponseDataset` in messages passthrough mode. The processor uses only the `prompt` portion for generation; the environment handles tool interactions at runtime.
- **SFT**: Load via `OpenAIFormatDataset` with `chat_key: "messages"`. The full conversation including tool calls is used for supervised training.

This dual-use pattern is demonstrated by the existing Patronus wordle data, which has both `algorithm=sft` and `algorithm=grpo` variants of the same trajectories.

#### Configuration (GRPO usage)

```yaml
data:
  max_input_seq_length: 4096
  shuffle: true
  train:
    data_path: /path/to/grpo-chat-completion-format.jsonl
  default:
    dataset_name: ResponseDataset        # Uses messages passthrough
    processor: "math_hf_data_processor"  # Or custom processor
    env_name: "math"                     # Or appropriate environment
```

#### Configuration (SFT usage of same data)

```yaml
data:
  max_input_seq_length: 4096
  add_bos: true
  add_eos: true
  add_generation_prompt: false
  shuffle: true
  train:
    dataset_name: openai_format
    data_path: /path/to/grpo-chat-completion-format.jsonl
    tool_key: "tools"
    use_preserving_dataset: true
  default:
    processor: "sft_processor"
```

---

### Format 6: NeMo Gym GRPO (Responses API Format) -- TOOL CALLING AT RUNTIME

**Example file**: `grpo-nemo-gym.jsonl`
**Dataset class**: `NemoGymDataset` (`nemo_rl/data/datasets/response_datasets/nemogym_dataset.py`)
**Processor**: `nemo_gym_data_processor`
**Tool calling**: **Yes** -- NeMo Gym manages the full multi-turn tool-calling loop at runtime

This is the format for **agentic, multi-turn tool-calling GRPO training** via NeMo Gym. Each JSONL line is a **complete JSON blob** that gets loaded as a raw string and stored in `extra_env_info`. NeMo Gym manages the full tool-calling rollout loop.

#### Structure

```json
{
  "id": 0,
  "responses_create_params": {
    "input": [
      {"role": "system", "content": "You are a customer service assistant."},
      {"role": "user", "content": "Check my order ORD-123 and update the address if needed."}
    ],
    "tools": [
      {"type": "function", "name": "lookup_order", "description": "...", "parameters": {...}},
      {"type": "function", "name": "update_shipping", "description": "...", "parameters": {...}}
    ],
    "parallel_tool_calls": false
  },
  "expected_tool_calls": ["lookup_order", "update_shipping"],
  "expected_final_address_city": "Seattle"
}
```

#### Key Differences from SFT Formats

- Uses `responses_create_params.input` (not `messages`) for the message list
- Tools are inside `responses_create_params.tools` (not at document level)
- Tool format uses `"name"` directly on the tool object (**OpenAI Responses API** style), not nested under `"function"` (see Tool Definition comparison below)
- The entire JSONL line is **opaque to NeMo RL** -- it's passed as-is to NeMo Gym
- Task-specific metadata fields (e.g., `expected_tool_calls`) are used by the gym's reward function
- Data is prepared by NeMo Gym's `ng_prepare_data` tool

#### How It Works

1. `NemoGymDataset` reads each JSONL line as a raw string
2. `nemo_gym_data_processor` stores the raw JSON in `extra_env_info` with a dummy `message_log`
3. During rollouts, NeMo Gym receives the `extra_env_info`, creates an OpenAI Responses API request
4. The model generates responses; NeMo Gym executes tool calls against the gym environment
5. Multi-turn loop continues until the model produces a final response or hits `max_rollout_turns`
6. The gym computes a reward based on task-specific criteria

#### Configuration

```yaml
data:
  max_input_seq_length: null   # NeMo Gym manages sequence length
  shuffle: true
  num_workers: 0
  train:
    data_path: /path/to/grpo-nemo-gym.jsonl
  validation:
    data_path: /path/to/validation.jsonl
  default:
    dataset_name: NemoGymDataset
    env_name: "nemo_gym"
    processor: "nemo_gym_data_processor"
    prompt_file: null
    system_prompt_file: null

env:
  should_use_nemo_gym: true
  nemo_gym:
    config_paths:
    - responses_api_models/vllm_model/configs/vllm_model_for_training.yaml
    - resources_servers/workplace_assistant/configs/workplace_assistant.yaml

grpo:
  max_rollout_turns: 1  # Multi-turn via tool calls within a single rollout turn
```

Reference: `examples/nemo_gym/grpo_workplace_assistant_nemotron_nano_v2_9b.yaml`

---

### Format 7: Game/Programmatic GRPO (No JSONL) -- TOOL CALLING VIA ENVIRONMENT

**Example**: `examples/run_grpo_sliding_puzzle.py`
**Dataset class**: Custom `IterableDataset` subclass
**Tool calling**: Via environment (not in data format)

For some GRPO tasks, data is generated programmatically in Python rather than loaded from JSONL files. The sliding puzzle example demonstrates this:

```python
# From examples/run_grpo_sliding_puzzle.py:55-119
def generate_puzzle_datum(tokenizer, game_config, max_moves, task_name, idx, add_system_prompt):
    # Generate random puzzle state
    initial_game_state = SlidingPuzzleGameLogic.generate(game_config)
    # Create prompt
    prompt_instructions = f"{welcome_message}\n\nCurrent Board State:\n{initial_render}\n..."
    # Tokenize
    tokenized_prompt = tokenizer(initial_prompt_content, ...)["input_ids"][0]
    # Build DatumSpec
    datum: DatumSpec = {
        "message_log": [{"role": "user", "content": initial_prompt_content, "token_ids": tokenized_prompt}],
        "length": len(tokenized_prompt),
        "extra_env_info": metadata,  # Game state for the environment
        "loss_multiplier": 1.0,
        "idx": idx,
        "task_name": task_name,
        "stop_strings": ["</action>"],
    }
    return datum
```

The environment (`SlidingPuzzleEnv`) handles multi-turn interaction: model generates an action, environment processes it, returns new state, repeats until solved or max moves.

---

## Running SFT on NeMo Gym Rollout Responses

**Yes, SFT can be run on NeMo Gym responses -- but a format conversion is required.**

NeMo Gym produces rollout data in the **OpenAI Responses API format**, while SFT requires the **OpenAI Chat Completion API format**. These are two different formats with different message structures, tool call representations, and tool definition schemas.

**Example file**: `sft-from-nemo-gym-rollouts.jsonl` (post-conversion)

### NeMo Gym Rollout Output Format (Responses API)

NeMo Gym rollouts (including trajectory collection via `is_trajectory_collection: true`) produce data with this structure:

```json
{
  "responses_create_params": {
    "input": [
      {"role": "system", "content": "You are an assistant."},
      {"role": "user", "content": "Schedule a meeting for Tuesday."}
    ],
    "tools": [
      {"type": "function", "name": "create_meeting", "description": "...", "parameters": {...}}
    ]
  },
  "response": {
    "output": [
      {"type": "function_call", "name": "check_calendar", "arguments": "{...}", "call_id": "call_001", "id": "fc_...", "status": "completed"},
      {"type": "function_call_output", "call_id": "call_001", "output": "{\"available\": true}", "id": null, "status": null},
      {"type": "function_call", "name": "create_meeting", "arguments": "{...}", "call_id": "call_002", "id": "fc_...", "status": "completed"},
      {"type": "function_call_output", "call_id": "call_002", "output": "{\"meeting_id\": \"MTG-123\"}", "id": null, "status": null},
      {"type": "message", "content": [{"type": "output_text", "text": "Meeting scheduled!"}]}
    ]
  },
  "reward": 1.0
}
```

### Required Conversion to SFT Format (Chat Completion API)

To use this data for SFT, convert it to `OpenAIFormatDataset` format:

| Responses API element | Chat Completion API equivalent |
|-----------------------|-------------------------------|
| `responses_create_params.input` | `messages` (initial system + user messages) |
| `response.output[type=function_call]` | `{"role": "assistant", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": ..., "arguments": ...}}]}` |
| `response.output[type=function_call_output]` | `{"role": "tool", "tool_call_id": call_id, "content": output}` |
| `response.output[type=message]` | `{"role": "assistant", "content": text}` |
| `responses_create_params.tools` (name at top level) | `tools` (name nested under `function`) |

### Conversion Pseudocode

```python
def convert_nemo_gym_rollout_to_sft(rollout: dict) -> dict:
    """Convert a NeMo Gym rollout to OpenAIFormatDataset SFT format."""
    rcp = rollout["responses_create_params"]

    # Start with the prompt messages
    messages = list(rcp["input"])

    # Convert response.output items to Chat Completion API messages
    for item in rollout["response"]["output"]:
        if item["type"] == "function_call":
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": item["call_id"],
                    "type": "function",
                    "function": {
                        "name": item["name"],
                        "arguments": item["arguments"],
                    }
                }]
            })
        elif item["type"] == "function_call_output":
            messages.append({
                "role": "tool",
                "tool_call_id": item["call_id"],
                "content": item["output"],
            })
        elif item["type"] == "message":
            content = item["content"]
            if isinstance(content, list):
                # Extract text from content parts
                text = " ".join(
                    part.get("text", "") for part in content
                    if part.get("type") in ("output_text", "text")
                )
            else:
                text = str(content)
            messages.append({"role": "assistant", "content": text})

    # Convert tools from Responses API style to Chat Completion API style
    tools = []
    for tool in rcp.get("tools", []):
        tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {}),
            }
        })

    return {"messages": messages, "tools": tools}
```

### Filtering by Reward

When converting NeMo Gym rollouts for SFT, you typically want to **filter for high-reward trajectories only**:

```python
# Only use successful rollouts for SFT
if rollout["reward"] >= reward_threshold:
    sft_example = convert_nemo_gym_rollout_to_sft(rollout)
    # Write to JSONL
```

This is the standard "rejection sampling + SFT" pipeline: run GRPO rollouts, filter the best ones, and SFT on those trajectories. The existing Patronus wordle data (`patronus/scripts/algorithms/sft/data/landing/wordle_10_examples/algorithm=sft/`) demonstrates this pattern.

### Pipeline Summary

```
NeMo Gym GRPO Training
    |
    |  (rollouts / trajectory collection)
    v
Responses API format (response.output with function_call/function_call_output/message)
    |
    |  (conversion script)
    v
Chat Completion API format (messages with assistant/tool_calls and tool)
    |
    |  (OpenAIFormatDataset + sft_processor)
    v
SFT Training
```

---

## Tool Call Message Format Reference

### Assistant Message with Tool Calls

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {
      "id": "call_abc123",
      "type": "function",
      "function": {
        "name": "tool_name",
        "arguments": "{\"param1\": \"value1\", \"param2\": 42}"
      }
    }
  ]
}
```

- `content` can be `null` or a string (assistant can provide text alongside tool calls)
- `arguments` is always a **JSON-encoded string**
- Multiple tool calls in a single message are supported (parallel tool use)

### Tool Response Message

```json
{
  "role": "tool",
  "tool_call_id": "call_abc123",
  "content": "Tool execution result as a string"
}
```

- `tool_call_id` must match the `id` from the corresponding `tool_calls` entry
- `content` is always a string (if the tool returns structured data, serialize it as JSON string)

### Tool Definition: Chat Completion API Format (SFT / `OpenAIFormatDataset`)

```json
{
  "type": "function",
  "function": {
    "name": "tool_name",
    "description": "What this tool does",
    "parameters": {
      "type": "object",
      "properties": {
        "param1": {"type": "string", "description": "First parameter"},
        "param2": {"type": "integer", "description": "Second parameter"}
      },
      "required": ["param1"],
      "additionalProperties": false
    }
  }
}
```

### Tool Definition: Responses API Format (NeMo Gym / `NemoGymDataset`)

```json
{
  "type": "function",
  "name": "tool_name",
  "description": "What this tool does",
  "parameters": {
    "type": "object",
    "properties": {
      "param1": {"type": "string", "description": "First parameter"}
    },
    "required": ["param1"],
    "additionalProperties": false
  }
}
```

Note: NeMo Gym uses `name` directly on the tool object (OpenAI Responses API format), while SFT uses `function.name` nested (Chat Completion API format). These are **two different OpenAI API conventions** and are NOT interchangeable.

---

## Format Comparison Tables

### SFT Formats

| Aspect | Chat Completion API Format | ResponseDataset (input/output) | ResponseDataset (messages) | General Conversations |
|--------|---------------------------|-------------------------------|---------------------------|----------------------|
| **`dataset_name`** | `openai_format` | `ResponseDataset` | `ResponseDataset` | `general-conversation-jsonl` |
| **Data key** | `messages` | `input` + `output` | `messages` | `conversations` |
| **Tool calling** | **Yes** | No | Partial* | No |
| **Multi-turn** | Yes | No (single turn) | Yes | Yes |
| **System messages** | In `messages` or via config | No | In `messages` | No |
| **Multimodal** | No | No | No | **Yes** |
| **Role names** | `system/user/assistant/tool` | N/A | `system/user/assistant/tool` | `human/gpt/agent` -> mapped |
| **Last message constraint** | Must be `assistant` | N/A | Must be `assistant` | No constraint |
| **`use_preserving_dataset`** | Available | N/A | N/A | N/A |
| **Extra fields** | Ignored | Ignored | Ignored | Media arrays |

### SFT vs GRPO

| Aspect | SFT (Chat Completion API) | Standard GRPO | NeMo Gym GRPO (Responses API) |
|--------|---------------------|---------------|---------------|
| **Data contains** | Full conversation | Prompt + ground truth | Opaque JSON blob |
| **Who generates completions** | Data (pre-recorded) | Model (during rollouts) | Model (via NeMo Gym) |
| **Tool call execution** | Pre-recorded in data | Environment or N/A | NeMo Gym runtime |
| **Message key** | `messages` | `input` / `output` | `responses_create_params.input` |
| **Tools key** | `tools` (document level) | N/A | `responses_create_params.tools` |
| **Dataset class** | `OpenAIFormatDataset` | `ResponseDataset` | `NemoGymDataset` |
| **Processor** | `sft_processor` | task-specific | `nemo_gym_data_processor` |
| **Loss computed on** | Assistant tokens only | Generated tokens | Generated tokens |
| **Reward source** | N/A (supervised) | Environment | NeMo Gym |
| **Multi-turn tool calls** | In the data | Environment loop | NeMo Gym loop |

---

## Comparison with Vanilla OpenAI Chat Completion API

The NeMo RL SFT format (`OpenAIFormatDataset`, `dataset_name: openai_format`) implements the Chat Completion API format. It is very close to the actual OpenAI Chat Completion API request format, with these differences:

| Aspect | OpenAI API | NeMo RL SFT |
|--------|-----------|-------------|
| **Container** | Single JSON request body | JSONL (one conversation per line) |
| **Messages location** | `request.messages` | `line.messages` |
| **Tools location** | `request.tools` | `line.tools` |
| **Message format** | Identical | Identical |
| **Tool call format** | Identical | Identical |
| **Extra fields** | `model`, `temperature`, etc. | Ignored (e.g., `session_id`, `task_name`) |
| **Schema enforcement** | API validates | `use_preserving_dataset: true` needed for heterogeneous schemas |

The NeMo Gym format uses the newer **OpenAI Responses API** convention where tools use `name` directly (not nested under `function`), and messages are in `input` (not `messages`).

---

## Required vs Optional Fields

### SFT: Chat Completion API Format (`openai_format`)

| Field | Required | Notes |
|-------|----------|-------|
| `messages` | Yes | Array of message objects |
| `messages[].role` | Yes | `system`, `user`, `assistant`, or `tool` |
| `messages[].content` | Yes* | *Can be `null` for assistant messages with `tool_calls` |
| `messages[].tool_calls` | No | Only on assistant messages |
| `messages[].tool_call_id` | No | Only on tool messages |
| `tools` | No | Tool definitions array; enables tool-calling training |
| Other fields | No | Ignored by NeMo RL (e.g., `session_id`, `task_name`) |

### SFT: ResponseDataset (input/output)

| Field | Required | Notes |
|-------|----------|-------|
| `input` key | Yes | Configurable via `input_key` (default: `"input"`) |
| `output` key | Yes | Configurable via `output_key` (default: `"output"`) |

### SFT: ResponseDataset (messages passthrough)

| Field | Required | Notes |
|-------|----------|-------|
| `messages` | Yes | Array of message objects (same as Chat Completion API format but no `tools` support) |

### SFT: General Conversations (`general-conversation-jsonl`)

| Field | Required | Notes |
|-------|----------|-------|
| `conversations` | Yes | Array of `{from, value}` objects |
| `conversations[].from` | Yes | `human`, `gpt`, `agent`, `user`, or `assistant` |
| `conversations[].value` | Yes | Text content, may include media tags |
| `image`, `video`, `sound` | No | Arrays of media file paths, referenced by tags |

### GRPO: Standard (ResponseDataset)

| Field | Required | Notes |
|-------|----------|-------|
| `input` key | Yes | Configurable via `input_key` (default: `"input"`) |
| `output` key | Yes | Configurable via `output_key` (default: `"output"`) |

### GRPO: NeMo Gym (NemoGymDataset)

The entire JSONL line is opaque to NeMo RL. Typical fields:

| Field | Required | Notes |
|-------|----------|-------|
| `id` | Yes | Unique sample identifier |
| `responses_create_params` | Yes | Responses API request params |
| `responses_create_params.input` | Yes | Message array |
| `responses_create_params.tools` | No | Tool definitions |
| Task-specific fields | Varies | Used by gym's reward function |

---

## Common Pitfalls

1. **`arguments` must be a JSON string**: `"{\"key\": \"value\"}"` not `{"key": "value"}`. The tokenizer's `apply_chat_template` expects this format.

2. **Last SFT message must be assistant**: `oai_format_dataset.py:193` will raise `AssertionError` otherwise. This applies to both `OpenAIFormatDataset` and `ResponseDataset` messages passthrough.

3. **Heterogeneous tool schemas need `use_preserving_dataset: true`**: Without it, HuggingFace's Dataset will add `None` values for missing keys across samples, corrupting tool argument structures. Only available in `OpenAIFormatDataset`.

4. **Sequence length truncation silently zeroes loss**: If a sample exceeds `max_input_seq_length`, it gets truncated and `loss_multiplier` is set to 0.0 (effectively skipped). Check your sequence length config.

5. **NeMo Gym tool format differs from SFT**: NeMo Gym uses Responses API style (`"name"` at top level) while SFT uses Chat Completion style (`"function": {"name": ...}`). Mixing them up will cause errors.

6. **Standard GRPO does not use tools in data**: For standard GRPO, tools are defined in the environment, not in the data file. The data only has prompts and ground truth.

7. **`ResponseDataset` is NOT for tool-calling SFT**: Even with messages passthrough, it lacks `tool_key` so tool definitions aren't passed to the chat template. Use `dataset_name: openai_format` (Chat Completion API format) instead.

8. **`GeneralConversationsJsonlDataset` is for multimodal, not tool-calling**: Its `conversations` format with `from`/`value` keys has no tool_call support. It's designed for interleaved image/audio/video content.

---

## Example Files in This Directory

| File | Format | Algorithm | Tool Calls | Description |
|------|--------|-----------|:----------:|-------------|
| `sft-multi-turn-with-tools.jsonl` | Chat Completion API | SFT | **Yes** | 3 multi-turn conversations with tool calls (customer service, knowledge retrieval, code execution) |
| `sft-from-nemo-gym-rollouts.jsonl` | Chat Completion API | SFT | **Yes** | 2 examples converted from Responses API format to Chat Completion API format (synonym extraction, workplace assistant) |
| `sft-response-dataset.jsonl` | ResponseDataset | SFT | No | 3 simple input/output pairs (thermodynamics, palindrome, TCP vs UDP) |
| `sft-response-dataset-messages.jsonl` | ResponseDataset (messages) | SFT | No | 2 multi-turn conversations using messages passthrough (coding Q&A) |
| `sft-general-conversations.jsonl` | General Conversations | SFT | No | 3 conversations in ShareGPT format (2 text-only, 1 with image tag) |
| `grpo-prompt-only.jsonl` | ResponseDataset | GRPO | No | 3 prompt/ground-truth pairs for standard GRPO |
| `grpo-chat-completion-format.jsonl` | Chat Completion API + metadata | GRPO | **Yes** | 3 full trajectories with tool calls + prompt/completion/cutoff_messages split (Patronus convention) |
| `grpo-nemo-gym.jsonl` | NemoGymDataset | GRPO | **Yes** (runtime) | 3 NeMo Gym examples with tool definitions for agentic rollouts |

---

## Source Files

| File | Purpose |
|------|---------|
| `nemo_rl/data/datasets/response_datasets/oai_format_dataset.py` | Chat Completion API format dataset loader (`OpenAIFormatDataset`) |
| `nemo_rl/data/datasets/response_datasets/response_dataset.py` | Simple input/output dataset (`ResponseDataset`) |
| `nemo_rl/data/datasets/response_datasets/general_conversations_dataset.py` | ShareGPT-style multimodal dataset (`GeneralConversationsJsonlDataset`) |
| `nemo_rl/data/datasets/response_datasets/nemogym_dataset.py` | NeMo Gym dataset, raw line loader (`NemoGymDataset`) |
| `nemo_rl/data/datasets/response_datasets/__init__.py` | `DATASET_REGISTRY` -- all 16 registered dataset classes |
| `nemo_rl/data/processors.py` | All data processors (`sft_processor`, `math_hf_data_processor`, `nemo_gym_data_processor`, etc.) |
| `nemo_rl/data/llm_message_utils.py` | Message formatting, tokenization, loss masking, `get_formatted_message_log()` |
| `nemo_rl/data/interfaces.py` | `DatumSpec`, `LLMMessageLogType` type definitions |
| `nemo_rl/data/__init__.py` | `ResponseDatasetConfig`, `DataConfig` TypedDicts |
| `nemo_rl/data/utils.py` | `setup_response_data()` shared by GRPO entry points |
| `examples/run_sft.py` | SFT entry point |
| `examples/run_grpo.py` | Standard GRPO entry point |
| `examples/run_grpo_sliding_puzzle.py` | Game GRPO with programmatic data generation |
| `examples/nemo_gym/run_grpo_nemo_gym.py` | NeMo Gym GRPO entry point |

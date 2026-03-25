# GRPO Training Walkthrough: Wordle Environment

This document traces one full GRPO training step using the native Wordle environment (`patronus/scripts/envs/wordle/`) as a concrete example. It answers common questions about what gets updated, where models live, and how the patronus-gym Wordle alternative compares.

**Related docs**: [Custom Environments](grpo-custom-environments.md) | [GRPO Parameters](grpo-parameters.md) | [GRPO Data and Environments](grpo-data-and-environments.md)

## Architecture Overview

GRPO has three decoupled components. Understanding where each lives and what each is responsible for is the key to understanding what gets updated during training.

```
┌─────────────────────┐    refit weights     ┌─────────────────────┐    text     ┌─────────────────────┐
│       POLICY        │ ──────────────────>  │   GENERATION ENGINE │ ────────>  │    ENVIRONMENT      │
│  (training weights) │                      │       (vLLM)        │            │    (WordleEnv)      │
│      on GPU         │                      │      on GPU         │            │     on CPU          │
│                     │  <──────────────────  │                     │  <──────── │                     │
│  gradient updates   │    loss / logprobs    │  generates text     │   reward   │  judges guesses     │
└─────────────────────┘                      └─────────────────────┘            └─────────────────────┘
                                                                                  no tools, no model
                                                                                  just text parsing
                                                                                  + game rules
```

**Policy** -- The learnable model. Its goal is to hold the authoritative copy of the weights, compute logprobs for the loss function, run backpropagation, and apply optimizer updates. This is the only component whose weights change during training.

**Generation Engine (vLLM)** -- A fast inference server. Its goal is to produce text from the model efficiently using KV-cache, continuous batching, and tensor parallelism. It holds a *copy* of the policy weights, refreshed via refit after each training step. It is separated from the policy because training frameworks (FSDP/Megatron) and inference frameworks (vLLM) shard and manage weights differently and each is optimized for its respective task. When used with NeMo Gym (Approach B), vLLM can also expose an OpenAI-compatible HTTP endpoint that supports structured tool calling -- but in the native Wordle setup, it just produces plain text.

**Environment (WordleEnv)** -- The reward function. Its goal is to take the generated text, evaluate it against task-specific rules, and return a scalar reward. It has no model, no GPU, no learnable parameters, and no tools. It is the oracle that tells GRPO whether a generation was good or bad. The `<guess>` tag is not a tool call -- it is a text convention that the environment parses with simple string matching.

**Key insight**: The Wordle environment is stateless and model-free. It contains no neural network. It receives text, parses a `<guess>` tag, checks the word against Wordle rules, and returns a reward. The only model in the system is the policy, which lives in the first two boxes.

### Where Do Tools Fit?

**The native Wordle environment has no tools.** NeMo RL's `EnvironmentInterface` is a simple `step(messages) → reward` contract -- it has no concept of tool schemas, function definitions, or structured tool calls. What looks like a "tool" (the `<guess>` tag) is actually just a text convention: the system prompt tells the model to wrap guesses in `<guess></guess>` tags, vLLM's `stop_strings: ["</guess>"]` halts generation after each guess, and `WordleRunner._parse_guess()` extracts the word via string matching. There is no OpenAI-style function calling, no tool schema injection, and no structured output constraint. The model outputs free-form text and the environment parses it.

This is a deliberate design choice. By keeping the environment interface minimal (text in, reward out), NeMo RL avoids coupling the training loop to any specific tool-calling format. The model learns the `<guess>` convention purely through the system prompt and GRPO reward signal (see [How Does the Model Know What Tools/Format to Use?](#how-does-the-model-know-what-toolsformat-to-use)).

**Patronus-gym Wordle, by contrast, has real tools.** Its `WordleGame.get_tools()` returns two Python callables -- `make_guess(word: str)` and `get_game_state()` -- which are automatically converted to OpenAI-compatible tool schemas via `tool_from_callable()`. When used through NeMo Gym, these schemas are passed to vLLM's OpenAI-compatible HTTP endpoint, the model generates structured function calls (not XML tags), and the gym agent framework executes them. This is only relevant when using [Approach B (patronus-gym via NeMo Gym)](#approach-b-patronus-gym-via-nemo-gym-integration) -- the native environment never touches this machinery.

## Step-by-Step: One GRPO Training Iteration

### Step 1: Data Generation

`IterableWordleDataset` generates prompts on-the-fly (no static dataset file). For each sample it:

1. Picks a random secret word from `words.txt` (e.g., `"crane"`)
2. Creates an initial user prompt: *"Let's play Wordle! I'm thinking of a 5-letter word..."*
3. Bundles metadata: `WordleMetadata(secret_word="crane", guesses=[], max_attempts=6)`
4. Sets `stop_strings: ["</guess>"]` so the generation engine stops after the model produces a guess tag

The dataloader yields a batch of `num_prompts_per_step` prompts (default: 32).

### Step 2: Batch Preparation

Each prompt is repeated `num_generations_per_prompt` times (default: 16) via `repeat_interleave`. This produces 32 x 16 = 512 samples. The repetition is what makes GRPO "group relative" -- later, the 16 responses to each prompt are compared against each other to compute advantages.

### Step 3: Weight Refit

Before generating, the latest trained weights are transferred from the **policy** to the **vLLM generation engine**:

- **Colocated mode** (default, same GPUs): Training workers create CUDA IPC handles and send them to vLLM via ZMQ sockets (`ipc:///tmp/{GPU_UUID}.sock`). Zero-copy on the same GPU.
- **Dedicated mode** (separate GPUs): A `StatelessProcessGroup` creates a standalone NCCL communicator that bridges the training and vLLM workers (which have independent `torch.distributed` worlds) for weight broadcast.

This ensures vLLM always generates with the most recently trained weights.

### Step 4: Multi-Turn Rollout

`run_multi_turn_rollout()` orchestrates up to `max_rollout_turns` (6 for Wordle) interaction turns:

**Turn 1 example:**

1. **vLLM generates** until it hits the `</guess>` stop string:
   ```
   I'll start with a common word. <guess>slate</guess>
   ```

2. **`WordleEnv.step()` processes the guess**:
   - `_parse_guess()` extracts `"slate"` from the `<guess>` tags
   - `is_valid_word()` validates against the word list
   - `get_feedback()` compares against secret word `"crane"`:
     ```
     Attempt 1/6: s - white, l - white, a - yellow, t - white, e - yellow
     ```
   - Returns: observation (feedback text), reward (0.0 -- not yet won), terminated (False)

3. **Observation appended** to the message log as a new user message. Generation continues.

**Subsequent turns** repeat until one of:
- **Correct guess**: reward from `GAME_SCORE_TABLE` (1 guess = 0.5, 2 = 0.8, 3 = 1.0, 4 = 0.7, 5 = 0.4, 6 = 0.2)
- **6 attempts exhausted**: reward = 0.0
- **Invalid format** (no valid `<guess>` tag): reward = 0.0, immediate termination

### Step 5: Advantage Estimation

After all 512 rollouts complete, GRPO groups the 16 generations for each prompt and computes advantages:

1. **Baseline**: mean reward across the 16 generations for that prompt (or leave-one-out mean if `use_leave_one_out_baseline: true`)
2. **Std**: standard deviation of the 16 rewards
3. **Advantage**: `(reward - baseline) / (std + epsilon)`

**Critical detail**: If all 16 generations for a prompt got the same reward (e.g., all failed or all won in the same number of guesses), then std = 0 and advantage = 0 for all of them. These samples contribute zero gradient signal. With `use_dynamic_sampling: true` (DAPO), such prompts are filtered out entirely and replaced with new prompts that have non-zero variance.

### Step 6: Logprob Computation

A forward pass through the **policy** computes `log p_new(tokens)` for all assistant tokens across all turns. If KL penalty is enabled (`reference_policy_kl_penalty > 0`), a second forward pass through the frozen reference model computes `log p_ref(tokens)`.

### Step 7: Policy Gradient Update

`ClippedPGLossFn` computes the loss:

```
ratio = exp(log p_new - log p_old)
clipped_ratio = clip(ratio, 1 - epsilon, 1 + epsilon)
pg_loss = -E[advantages * min(ratio, clipped_ratio)]
kl_loss = beta * KL(policy || reference)
total_loss = pg_loss + kl_loss
```

Backpropagation updates the policy weights. The generation engine's weights are now stale: `POLICY_GENERATION_STALE = True`.

### Step 8: Loop

Back to Step 3. The updated weights are refitted to vLLM, new prompts are sampled, and the next training step begins.

## Does the Model in the Environment Get Updated?

**No. The environment has no model.**

`WordleEnv` is a CPU-only Ray actor (`num_gpus=0`) that knows only:
- Wordle game rules (5-letter words, green/yellow/white feedback)
- A word list (`words.txt`)

It receives the model's text output as a string, parses the `<guess>` tag, checks the guess against the secret word, and returns a reward. It never loads, stores, or modifies any neural network weights.

The model that *generates* the guesses lives in the **vLLM generation engine**, which is a separate component. After each training step, updated weights flow from the **policy** (training) to **vLLM** (generation) via the refit mechanism described in Step 3.

```
Policy (trains) ──refit──> vLLM (generates) ──text──> WordleEnv (judges)
     ^                                                      │
     └──────── gradient update from rewards ────────────────┘
```

**How to "update the model"**: The model improves automatically through GRPO training. After training, save a checkpoint (`checkpointing.save_period`) and load it for inference. The environment doesn't need updating because it never had a model.

## How Does the Model Know What Tools/Format to Use?

The model starts training with no built-in knowledge of `<guess>` tags or Wordle-specific tool calls. Three mechanisms work together to make it produce the right output format -- and understanding their interplay explains why GRPO works even for novel formats.

### Mechanism 1: The System Prompt (Bootstrapping)

The system prompt explicitly teaches the format. In `patronus/scripts/envs/wordle/run_grpo_wordle.py`:

```python
SYSTEM_PROMPT = (
    "You are playing Wordle. Your goal is to guess a secret 5-letter English word.\n"
    "After each guess you receive feedback:\n"
    "  - green  = correct letter in the correct position\n"
    "  - yellow = correct letter in the wrong position\n"
    "  - white  = letter not in the word\n"
    "Use the feedback to narrow down your next guess.\n"
    "Submit each guess inside <guess></guess> tags, for example: <guess>crane</guess>\n"
    "Think step-by-step before each guess."
)
```

This prompt is injected as the system message in every rollout. It tells the model *what format to use* but provides no guarantee the model will comply -- especially early in training, the model may produce malformed output, ignore the tags, or hallucinate different formats.

**This is necessary but not sufficient.** An instruction-tuned model can follow the system prompt with some reliability from the start, but it will be inconsistent. The real question is: how does it go from "sometimes follows the format" to "reliably follows the format every time"?

### Mechanism 2: Base Model Pretraining (Prior Knowledge)

Instruction-tuned models like Qwen2.5-1.5B-Instruct have been trained on millions of examples of following formatting instructions, producing XML/HTML tags, and structured outputs. This gives the model a strong prior for:

- Generating well-formed XML-like tags (`<guess>...</guess>`)
- Following system prompt instructions about output format
- Producing structured responses when asked

For NeMo Gym tool-calling environments, the base model's pretraining matters even more. Models like Qwen3 and Nemotron-Nano were specifically trained on tool-calling data and know formats like Hermes-style function calls. vLLM's `tool_parser` configuration leverages this:

```yaml
# In NeMo Gym configs:
http_server_serving_chat_kwargs:
  enable_auto_tools: true
  tool_parser: hermes  # or nemotron_json
```

`enable_auto_tools` injects tool schemas into the chat template in the model's native format. `tool_parser` constrains vLLM's decoding to parse structured tool calls from the output. This means for tool-calling environments, the model's pretraining provides a much stronger starting point than for arbitrary custom tags.

**But pretraining alone doesn't teach the model *when* to call tools or *which* tool to call in a given situation.** That's where GRPO comes in.

### Mechanism 3: GRPO Reward Signal (The Actual Learning)

This is the mechanism that turns a model that "sometimes follows the format" into one that "reliably follows the format and plays Wordle well." It works through differential reward:

**Format compliance is enforced by the reward structure:**

| Model output | What happens | Reward |
|---|---|---|
| `<guess>crane</guess>` (valid format, valid word) | Game proceeds normally | 0.2 - 1.0 based on outcome |
| `I think the word might be crane` (no tags) | `_parse_guess()` returns None, episode terminates | **0.0** |
| `<guess>xyzqw</guess>` (valid format, invalid word) | Word rejected, model can retry | 0.0 for this turn |
| `<guess>crane` (malformed tag) | Parse fails, episode terminates | **0.0** |

In GRPO's advantage estimation (Step 5), the 16 generations per prompt are compared against each other. Consider what happens early in training:

- 10 out of 16 generations use proper `<guess>` tags → some get positive rewards
- 6 out of 16 produce malformed output → all get reward 0.0
- The 10 valid outputs have *above-baseline* advantage → their probability **increases**
- The 6 invalid outputs have *below-baseline* advantage → their probability **decreases**

Over hundreds of training steps, this selection pressure is relentless. Every malformed output is a wasted generation that drags down the baseline for nothing. The policy converges toward always producing valid format because:

1. Valid format is a **necessary condition** for any positive reward
2. The group comparison (16 generations) ensures format-violating outputs are always disadvantaged relative to format-compliant ones
3. The clipped policy gradient prevents catastrophic forgetting of the format once learned

### How the Three Mechanisms Interact

```
                    Training step 0          Training step 100        Training step 1000
                    ┌─────────────┐          ┌─────────────┐          ┌──────────────┐
System prompt:      │ "Use <guess> │          │ Same prompt  │          │ Same prompt   │
                    │  tags"       │          │              │          │               │
                    └──────┬──────┘          └──────┬──────┘          └──────┬───────┘
                           │                        │                        │
Base model prior:   ~60% compliance          ~60% (unchanged)        ~60% (unchanged)
                           │                        │                        │
GRPO reinforcement:  N/A (no training yet)    +35% from rewards       +40% from rewards
                           │                        │                        │
Effective compliance: ~60%                    ~95%                     ~99.9%
                           │                        │                        │
Wordle skill:       Random guesses           Basic letter elimination  Strategic play
```

The system prompt and pretraining provide the **bootstrap** -- enough initial compliance that some rollouts succeed and produce reward signal. GRPO then **amplifies** correct behavior through thousands of reward-weighted gradient updates. Without the bootstrap, early training would produce zero rewards everywhere (no gradient signal). Without GRPO, the model would plateau at whatever compliance rate the system prompt achieves.

### Implications for Custom Environments

When designing a new environment for GRPO training:

1. **Always provide clear format instructions in the system prompt.** The model needs enough initial compliance to generate *some* reward signal. If your format is too unusual for the base model to follow even occasionally, training will stall.

2. **Prefer formats the base model already knows.** XML-like tags, JSON, markdown -- these work better than invented syntax because the model has stronger priors from pretraining.

3. **Make format violations produce zero reward.** This is critical. If malformed outputs get partial credit, the model has less pressure to fix its formatting. The Wordle environment terminates immediately on parse failure -- this is intentional.

4. **Use `stop_strings` to bound generation.** Setting `stop_strings: ["</guess>"]` prevents the model from generating past the tag, keeping outputs clean and reducing wasted tokens.

5. **For tool-calling environments, leverage vLLM's `tool_parser`.** If your environment uses function calls, configure `enable_auto_tools: true` and the appropriate `tool_parser` for your model. This adds a decoder-level constraint that dramatically improves initial compliance.

## Can patronus-gym Wordle Be Used with GRPO?

**Yes, via the NeMo Gym integration (`nemo_rl/environments/nemo_gym.py`).**

There are two architecturally different approaches to using Wordle (or any environment) with GRPO:

### Approach A: Native NeMo RL Environment (current setup)

This is what `patronus/scripts/envs/wordle/` implements.

- `WordleEnv` is a Ray actor implementing `EnvironmentInterface.step()`
- GRPO's `run_multi_turn_rollout()` orchestrates the loop: generate -> env.step() -> generate -> env.step() -> ...
- Generation happens in vLLM, environment just evaluates
- Simple, lightweight, low overhead
- **The model generating responses IS the policy being trained** -- it always uses the latest weights after refit

### Approach B: patronus-gym via NeMo Gym integration

patronus-gym environments (like its Wordle) have their own agent framework (`PydAgent` or `OAIAgent`) that orchestrates tool calls (`make_guess`, `get_game_state`). NeMo Gym wraps this:

1. A NeMo Gym server stack is spawned that proxies LLM calls to vLLM's HTTP server
2. The vLLM HTTP server is the same generation engine used by GRPO, exposed via `expose_http_server: true`
3. NeMo Gym's `run_rollouts()` replaces `run_multi_turn_rollout()` -- the gym framework handles multi-turn orchestration
4. **The model IS updated**: vLLM weights are refitted before each rollout batch, and the gym's HTTP calls hit the updated vLLM endpoints (same URLs, new weights)

### Key Differences

| Aspect | Native (`wordle_env.py`) | patronus-gym via NeMo Gym |
|--------|--------------------------|---------------------------|
| Environment runs on | CPU Ray actor | NeMo Gym server stack |
| Generation orchestration | NeMo RL's `run_multi_turn_rollout()` | NeMo Gym agent framework |
| Model access | Direct vLLM API | HTTP proxy to vLLM |
| Tool calling | Tag parsing (`<guess>`) | Native tool use (`make_guess()`) |
| Weight updates | Refit before rollout batch | Same -- refit updates vLLM, HTTP endpoints serve new weights |
| Overhead | Low (in-process Ray calls) | Higher (HTTP, server processes) |
| Multi-turn control | `max_rollout_turns` in GRPO config | Gym agent's turn limit |
| When to use | Simple environments, direct control | Complex tool-using agents, existing gym environments |

### How to Use patronus-gym Wordle with GRPO

Follow the pattern in `examples/nemo_gym/run_grpo_nemo_gym.py`:

1. Enable async vLLM with HTTP server:
   ```yaml
   policy:
     generation:
       vllm_cfg:
         async_engine: true
         expose_http_server: true
   ```

2. Configure NeMo Gym in the environment section:
   ```yaml
   env:
     should_use_nemo_gym: true
     nemo_gym:
       # gym-specific configuration
   ```

3. GRPO automatically detects `should_use_nemo_gym: true` and calls `run_async_nemo_gym_rollout()` instead of `run_multi_turn_rollout()`. The NeMo Gym server receives the vLLM base URLs from `policy_generation.dp_openai_server_base_urls` and routes all LLM calls through them.

## Summary

| Question | Answer |
|----------|--------|
| Does the environment have a model? | No. `WordleEnv` is pure game logic on CPU. |
| Does the model generating guesses get updated? | Yes. Weights are refitted from policy to vLLM after each training step. |
| Can patronus-gym Wordle be used? | Yes, via NeMo Gym integration. Same weight update mechanism. |
| Which approach is better? | Native for simple envs. NeMo Gym for complex tool-using agents or reusing existing gym environments. |

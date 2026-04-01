# Building Custom Environments for GRPO

> **Summary:** How NeMo RL environments work internally and how to build a custom one. Uses Wordle as a running example, following the sliding puzzle pattern.

**Related documents:**
- [GRPO Data and Environments](grpo-data-and-environments.md) -- built-in environments and data formats
- [GRPO Parameters](grpo-parameters.md) -- complete parameter reference
- [GRPO Examples](grpo-examples.md) -- practical examples

---

## How Environments Work

An **environment** in NeMo RL takes a batch of LLM responses (message logs) and returns rewards, observations, and termination signals. Environments run as **Ray remote actors** to allow parallel reward computation.

### The EnvironmentInterface contract

Every environment implements two methods defined in `nemo_rl/environments/interfaces.py`:

```python
class EnvironmentInterface(abc.ABC, Generic[MetadataT]):

    @abc.abstractmethod
    def step(
        self,
        message_log_batch: list[LLMMessageLogType],
        metadata: list[MetadataT],
    ) -> EnvironmentReturn[MetadataT]:
        """Process a batch of LLM interactions and return rewards."""

    @abc.abstractmethod
    def global_post_process_and_metrics(
        self, batch: BatchedDataDict
    ) -> tuple[BatchedDataDict, dict]:
        """Post-process after all rollouts and return metrics."""
```

- `step()` receives a batch of OpenAI-API-style message logs and per-sample metadata. It returns an `EnvironmentReturn` with rewards, observations for the next turn, and termination flags.
- `global_post_process_and_metrics()` runs once after all rollouts in a step complete. Use it to compute aggregate metrics (win rate, average guesses, etc.) and optionally modify the batch.

### EnvironmentReturn fields

`EnvironmentReturn` is a NamedTuple (defined in `nemo_rl/environments/interfaces.py`) where **all fields are batched**:

| Field | Type | Description |
|-------|------|-------------|
| `observations` | `list[dict[str, str]]` | Next observation per sample (role + content message) |
| `metadata` | `list[MetadataT]` | Updated metadata per sample (`None` if terminated) |
| `next_stop_strings` | `list[list[str] \| None]` | Stop strings for the next generation turn per sample |
| `rewards` | `Tensor` | Float reward per sample |
| `terminateds` | `Tensor` | Boolean per sample -- whether the episode ended |
| `answers` | `list[str \| None] \| None` | Extracted answers (optional, used by some environments) |

### The environment registry

`ENV_REGISTRY` in `nemo_rl/environments/utils.py` maps string names to Ray actor class fully-qualified names:

```python
ENV_REGISTRY: Dict[str, EnvRegistryEntry] = {
    "math_default":   {"actor_class_fqn": "nemo_rl.environments.math_environment.MathEnvironment"},
    "math":           {"actor_class_fqn": "nemo_rl.environments.math_environment.MathEnvironment"},
    "math_multi_reward": {"actor_class_fqn": "nemo_rl.environments.math_environment.MathMultiRewardEnvironment"},
    "code":           {"actor_class_fqn": "nemo_rl.environments.code_environment.CodeEnvironment"},
    "reward_model":   {"actor_class_fqn": "nemo_rl.environments.reward_model_environment.RewardModelEnvironment"},
    "code_jaccard":   {"actor_class_fqn": "nemo_rl.environments.code_jaccard_environment.CodeJaccardEnvironment"},
    "vlm":            {"actor_class_fqn": "nemo_rl.environments.vlm_environment.VLMEnvironment"},
    # Note: "nemo_gym" is registered at runtime via create_env(), not in the static registry
}
```

### create_env() and register_env()

- **`create_env(env_name, env_config)`** looks up `env_name` in `ENV_REGISTRY`, resolves the actor class, sets up the Python environment (including virtual environments for isolated worker types), and instantiates the Ray actor with `env_config`.

- **`register_env(env_name, actor_class_fqn)`** adds a new entry to `ENV_REGISTRY` at runtime. Call this before `create_env()` if your environment isn't in the built-in registry.

```python
from nemo_rl.environments.utils import register_env

register_env("wordle", "my_project.environments.wordle.WordleEnv")
```

---

## Data to Environment Wiring

Understanding how data flows from YAML config to environment reward computation:

### 1. env_name links datasets to environments

In your YAML config, `data.default.env_name` (or per-dataset `env_name`) specifies which environment handles each dataset:

```yaml
data:
  default:
    env_name: "wordle"    # all datasets use the "wordle" environment
```

### 2. extract_necessary_env_names() scans the data config

`extract_necessary_env_names()` in `nemo_rl/data/datasets/utils.py` collects all unique `env_name` values from the `train`, `validation`, and `default` sections of the data config.

### 3. setup_response_data() creates environments

`setup_response_data()` in `nemo_rl/data/utils.py` iterates over the extracted env names, calls `create_env()` for each, and builds a `task_to_env` mapping:

```python
env_name_list = extract_necessary_env_names(data_config)
envs = {}
for env_name in env_name_list:
    envs[env_name] = create_env(env_name, env_configs[env_name])
```

### 4. calculate_rewards() dispatches to environments

During rollouts, `calculate_rewards()` in `nemo_rl/experience/rollouts.py` groups message logs by `task_name`, dispatches each group to the corresponding environment via `task_to_env`, and aggregates the `EnvironmentReturn` results.

### 5. Multi-turn rollouts

For game environments, `run_multi_turn_rollout()` in `nemo_rl/experience/rollouts.py` loops:

1. Generate LLM response (with `stop_strings` from the previous environment step)
2. Call `calculate_rewards()` to get environment feedback
3. Append the environment observation to the message log
4. Repeat until `terminated` or `max_rollout_turns` reached

### Data flow diagram

```
YAML config
  env.wordle         --> create_env("wordle", cfg) --> WordleEnv (Ray actor)
  data.default.env_name: "wordle"                  --> task_to_env["wordle"] = WordleEnv

Training loop (per step):
  Prompt batch
    --> policy generates response (vLLM)
    --> calculate_rewards(batch, task_to_env)
        --> WordleEnv.step(message_logs, metadata)
        --> returns rewards, observations, terminateds
    --> (if multi-turn) append observation, generate again
    --> final rewards --> advantage estimation --> policy gradient loss
```

---

## Building a Wordle Environment (Step by Step)

This section walks through creating a `WordleEnvironment` for GRPO training, adapting the [patronus-gym Wordle game](https://github.com/patronus-ai/patronus-gym/tree/main/envs/wordle/) into a NeMo RL environment. The structure follows the sliding puzzle pattern (`nemo_rl/environments/games/sliding_puzzle.py`).

### Step 1: Define Config and Metadata types

```python
from typing import Any, TypedDict

class WordleEnvConfig(TypedDict):
    words_bank_path: str    # Path to the word list file
    max_attempts: int       # Maximum guesses allowed (typically 6)

class WordleMetadata(TypedDict):
    secret_word: str        # The word to guess
    guesses: list[str]      # Guesses made so far
    max_attempts: int       # Max attempts for this episode
```

- `WordleEnvConfig` is passed to the Ray actor constructor (from `env.wordle.cfg` in YAML).
- `WordleMetadata` is stored per-sample in `extra_env_info` and updated each turn.

### Step 2: Implement the game runner

The runner handles single-sample game logic. It parses the LLM's guess, evaluates it against the secret word, and returns the environment response.

```python
from typing import Optional
from nemo_rl.data.interfaces import LLMMessageLogType

# Efficiency scoring from patronus-gym wordle_core/rewards.py
GAME_SCORE_TABLE: dict[int, float] = {
    1: 0.5,   # Pure luck
    2: 0.8,   # Impressive but partly lucky
    3: 1.0,   # Near-optimal play (~3.42 avg for optimal)
    4: 0.7,   # Solid but below optimal
    5: 0.4,   # Scraped by
    6: 0.2,   # Barely made it
}

class WordleRunner:
    def __init__(self, words: set[str]):
        self.words = words

    def _parse_guess(self, text: str) -> Optional[str]:
        """Parse guess from <guess>WORD</guess> tags."""
        text_lower = text.lower()
        start = text_lower.rfind("<guess>")
        if start == -1:
            return None
        end = text_lower.find("</guess>", start + 7)
        if end == -1:
            return None
        return text[start + 7:end].strip().lower()

    def _get_feedback(self, guess: str, secret: str) -> str:
        """Generate Wordle-style letter feedback."""
        feedback_lines = []
        for i, char in enumerate(guess):
            if char == secret[i]:
                feedback_lines.append(f"{char.upper()} - correct position")
            elif char in secret:
                feedback_lines.append(f"{char.upper()} - wrong position")
            else:
                feedback_lines.append(f"{char.upper()} - not in word")
        return "\n".join(feedback_lines)

    def process_turn(
        self,
        message_log: LLMMessageLogType,
        metadata: WordleMetadata,
    ) -> tuple[
        dict[str, str],          # observation
        float,                   # reward
        bool,                    # terminated
        Optional[list[str]],     # next_stop_strings
        Optional[WordleMetadata],# next_metadata
        Optional[list[str]],     # answers
    ]:
        secret_word = metadata["secret_word"]
        guesses = list(metadata["guesses"])  # copy
        max_attempts = metadata["max_attempts"]
        reward = 0.0
        terminated = False
        next_stop_strings = ["</guess>"]

        # Parse the LLM's guess from the last assistant message
        last_content = ""
        if message_log and message_log[-1]["role"] == "assistant":
            last_content = message_log[-1]["content"].strip()

        parsed_guess = self._parse_guess(last_content)

        if parsed_guess is None:
            observation = {
                "role": "environment",
                "content": "<feedback>Invalid format. Submit your guess using "
                           "<guess>WORD</guess> tags.</feedback>\n",
            }
            return observation, 0.0, False, next_stop_strings, metadata, None

        if len(parsed_guess) != 5:
            observation = {
                "role": "environment",
                "content": f"<feedback>'{parsed_guess}' is not 5 letters. "
                           f"Try again.</feedback>\n",
            }
            return observation, 0.0, False, next_stop_strings, metadata, None

        if parsed_guess not in self.words:
            observation = {
                "role": "environment",
                "content": f"<feedback>'{parsed_guess}' is not in the word list. "
                           f"Try again.</feedback>\n",
            }
            return observation, 0.0, False, next_stop_strings, metadata, None

        # Valid guess -- update state
        guesses.append(parsed_guess)
        attempt_num = len(guesses)
        next_metadata = WordleMetadata(
            secret_word=secret_word,
            guesses=guesses,
            max_attempts=max_attempts,
        )

        if parsed_guess == secret_word:
            # Won!
            reward = GAME_SCORE_TABLE.get(attempt_num, 0.0)
            terminated = True
            observation = {
                "role": "environment",
                "content": f"<feedback>Correct! The word was {secret_word.upper()}. "
                           f"Solved in {attempt_num} guess(es).</feedback>\n",
            }
            return observation, reward, terminated, None, None, [secret_word]

        if attempt_num >= max_attempts:
            # Lost
            terminated = True
            feedback = self._get_feedback(parsed_guess, secret_word)
            observation = {
                "role": "environment",
                "content": f"<feedback>{feedback}\n\nGame over! "
                           f"The word was: {secret_word.upper()}</feedback>\n",
            }
            return observation, 0.0, terminated, None, None, [secret_word]

        # Game continues
        feedback = self._get_feedback(parsed_guess, secret_word)
        remaining = max_attempts - attempt_num
        observation = {
            "role": "environment",
            "content": f"<feedback>{feedback}\n\n"
                       f"Attempt {attempt_num}/{max_attempts}. "
                       f"{remaining} guess(es) remaining.</feedback>\n",
        }
        return observation, 0.0, False, next_stop_strings, next_metadata, None
```

Key design decisions:
- **Tag-based action parsing** (`<guess>WORD</guess>`) follows the same pattern as the sliding puzzle's `<action>...</action>` tags.
- **Invalid guesses don't terminate** -- the model gets another chance (but the turn still counts toward `max_rollout_turns`).
- **Rewards are only non-zero on the winning turn**, using the efficiency scoring from `patronus-gym`.

### Step 3: Implement the Ray actor

```python
import ray
import torch
from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn

@ray.remote  # pragma: no cover
class WordleEnv(EnvironmentInterface[WordleMetadata]):
    """Wordle environment (Ray Actor)."""

    def __init__(self, cfg: WordleEnvConfig):
        words_bank_path = cfg["words_bank_path"]
        with open(words_bank_path) as f:
            self.words = {w.strip().lower() for w in f}
        self.runner = WordleRunner(self.words)

    def step(
        self,
        message_log_batch: list[LLMMessageLogType],
        metadata: list[WordleMetadata],
    ) -> EnvironmentReturn[WordleMetadata]:
        results = [
            self.runner.process_turn(log, meta)
            for log, meta in zip(message_log_batch, metadata)
        ]

        observations, rewards, terminateds = [], [], []
        all_stop_strings, all_metadata, all_answers = [], [], []

        for obs, rew, term, stops, meta, answ in results:
            observations.append(obs)
            rewards.append(rew)
            terminateds.append(term)
            all_stop_strings.append(stops)
            all_metadata.append(meta)
            all_answers.append(answ)

        return EnvironmentReturn(
            observations=observations,
            metadata=all_metadata,
            next_stop_strings=all_stop_strings,
            rewards=torch.tensor(rewards, dtype=torch.float32),
            terminateds=torch.tensor(terminateds, dtype=torch.bool),
            answers=all_answers,
        )

    def global_post_process_and_metrics(
        self, batch: BatchedDataDict
    ) -> tuple[BatchedDataDict, dict]:
        final_rewards = batch.get(
            "total_reward", torch.tensor([0.0] * len(batch["idx"]))
        )
        win_rate = (
            (final_rewards > 0.0).float().mean().item()
            if len(final_rewards) > 0
            else 0.0
        )
        avg_reward = (
            final_rewards.mean().item()
            if len(final_rewards) > 0
            else 0.0
        )
        return batch, {
            "wordle_win_rate": win_rate,
            "wordle_avg_reward": avg_reward,
        }
```

Note the `# pragma: no cover` on the `@ray.remote` decorator -- Ray actors run in separate processes so coverage doesn't apply (per project convention).

### Step 4: Register the environment

**Option A: Add to `ENV_REGISTRY`** in `nemo_rl/environments/utils.py`:

```python
ENV_REGISTRY: Dict[str, EnvRegistryEntry] = {
    # ... existing entries ...
    "wordle": {
        "actor_class_fqn": "nemo_rl.environments.games.wordle.WordleEnv",
    },
}
```

**Option B: Register at runtime** in your entry-point script:

```python
from nemo_rl.environments.utils import register_env

register_env("wordle", "my_project.environments.wordle.WordleEnv")
```

Option A is preferred if you're contributing to the NeMo RL codebase. Option B works for external projects.

### Step 5: YAML configuration

```yaml
# grpo_wordle.yaml
defaults: "grpo_math_1B.yaml"

grpo:
  num_prompts_per_step: 32
  num_generations_per_prompt: 16
  max_rollout_turns: 6          # Max Wordle guesses
  max_num_steps: 5000

policy:
  model_name: "Qwen/Qwen2.5-1.5B-Instruct"
  max_total_sequence_length: 1024
  generation:
    stop_strings: null           # Overridden per-turn by next_stop_strings

data:
  add_system_prompt: false
  shuffle: false

env:
  wordle:
    cfg:
      words_bank_path: "/path/to/words.txt"
      max_attempts: 6
```

Key config points:
- **`grpo.max_rollout_turns: 6`** limits the multi-turn loop to 6 guesses (matching Wordle rules). Invalid guesses still consume turns, so the environment's `max_attempts` provides the game-level limit while `max_rollout_turns` provides the rollout-level limit.
- **`env.wordle.cfg`** is passed directly to the `WordleEnv.__init__()` constructor.

### Step 6: Data generation (IterableWordleDataset)

For game environments, you generate prompts procedurally rather than loading from a file. Follow the `IterablePuzzleDataset` pattern from `examples/run_grpo_sliding_puzzle.py`:

```python
import itertools
import secrets
from typing import Iterator

from torch.utils.data import IterableDataset

from nemo_rl.data.interfaces import DatumSpec, LLMMessageLogType

def generate_wordle_datum(
    tokenizer,
    words: list[str],
    max_attempts: int,
    task_name: str,
    idx: int,
    add_system_prompt: bool,
) -> DatumSpec:
    """Generate a single Wordle prompt with a random secret word."""
    secret_word = secrets.choice(words)
    prompt_text = (
        f"Let's play Wordle! Guess the 5-letter secret word.\n"
        f"You have {max_attempts} attempts.\n"
        f"After each guess you'll receive feedback:\n"
        f"  - 'correct position' = right letter, right spot\n"
        f"  - 'wrong position'   = right letter, wrong spot\n"
        f"  - 'not in word'      = letter not present\n\n"
        f"Submit each guess inside <guess></guess> tags, e.g.: <guess>crane</guess>\n"
        f"Think step-by-step before guessing."
    )

    prompt_content = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_system_prompt=add_system_prompt,
        add_generation_prompt=True,
        add_special_tokens=False,
    ).strip()

    token_ids = tokenizer(
        prompt_content, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0]

    message_log: LLMMessageLogType = [
        {"role": "user", "content": prompt_content, "token_ids": token_ids}
    ]

    metadata = WordleMetadata(
        secret_word=secret_word,
        guesses=[],
        max_attempts=max_attempts,
    )

    return {
        "message_log": message_log,
        "length": len(token_ids),
        "extra_env_info": metadata,      # <-- passed as metadata to env.step()
        "loss_multiplier": 1.0,
        "idx": idx,
        "task_name": task_name,
        "stop_strings": ["</guess>"],    # <-- initial stop strings
    }


class IterableWordleDataset(IterableDataset):
    """Generates Wordle prompts indefinitely."""

    def __init__(self, tokenizer, words, max_attempts, task_name,
                 add_system_prompt, length):
        super().__init__()
        self.tokenizer = tokenizer
        self.words = words
        self.max_attempts = max_attempts
        self.task_name = task_name
        self.add_system_prompt = add_system_prompt
        self.length = length

    def __iter__(self) -> Iterator[DatumSpec]:
        for i in itertools.count():
            yield generate_wordle_datum(
                tokenizer=self.tokenizer,
                words=self.words,
                max_attempts=self.max_attempts,
                task_name=self.task_name,
                idx=i,
                add_system_prompt=self.add_system_prompt,
            )

    def __len__(self):
        return self.length
```

Key points:
- **`extra_env_info`** carries the `WordleMetadata` (secret word, empty guesses list, max attempts). This is passed as `metadata` to `WordleEnv.step()` on the first turn.
- **`stop_strings: ["</guess>"]`** tells vLLM to stop generation when the model outputs `</guess>`, so each turn produces exactly one guess.
- **`task_name`** must match the key in `task_to_env` so `calculate_rewards()` routes to the correct environment.

### Step 7: Entry-point script

The entry point follows the same pattern as `examples/run_grpo_sliding_puzzle.py`:

```python
def setup_wordle_data(tokenizer, env_cfg, task_name, length, val_length,
                      add_system_prompt):
    env_config = env_cfg[task_name]
    words_bank_path = env_config["cfg"]["words_bank_path"]

    with open(words_bank_path) as f:
        words = [w.strip().lower() for w in f]

    env = WordleEnv.options(num_gpus=0).remote(cfg=dict(env_config["cfg"]))
    task_to_env = {task_name: env}

    dataset = IterableWordleDataset(
        tokenizer=tokenizer,
        words=words,
        max_attempts=env_config["cfg"]["max_attempts"],
        task_name=task_name,
        add_system_prompt=add_system_prompt,
        length=length,
    )
    val_dataset = IterableWordleDataset(
        tokenizer=tokenizer,
        words=words,
        max_attempts=env_config["cfg"]["max_attempts"],
        task_name=task_name,
        add_system_prompt=add_system_prompt,
        length=val_length,
    )
    return dataset, val_dataset, task_to_env, task_to_env


def main():
    # ... parse args, load config (same as sliding puzzle) ...
    dataset, val_dataset, task_to_env, val_task_to_env = setup_wordle_data(
        tokenizer=tokenizer,
        env_cfg=config["env"],
        task_name="wordle",
        length=ds_length,
        val_length=config["grpo"]["max_val_samples"],
        add_system_prompt=config["data"]["add_system_prompt"],
    )

    policy, policy_generation, cluster, dataloader, val_dataloader, \
        loss_fn, logger, checkpointer, grpo_state, master_config = \
        setup(config, tokenizer, dataset, val_dataset)

    grpo_train(
        policy, policy_generation, dataloader, val_dataloader, tokenizer,
        loss_fn, task_to_env, val_task_to_env, logger, checkpointer,
        grpo_state, master_config,
    )
```

For game environments, you bypass `setup_response_data()` and directly construct the `task_to_env` mapping, since the dataset is procedurally generated rather than loaded from HuggingFace.

### Multi-turn rollout flow

With the above setup, the GRPO training loop calls `run_multi_turn_rollout()` which:

1. **Turn 1**: vLLM generates until `</guess>` -> `calculate_rewards()` calls `WordleEnv.step()` -> returns feedback observation + reward
2. **Turn 2**: Feedback appended to message log -> vLLM generates next guess -> environment evaluates
3. **...repeats until terminated or `max_rollout_turns` reached**
4. Final rewards are used for advantage estimation and policy gradient update

---

## Reference: Sliding Puzzle Pattern

The **sliding puzzle** (`nemo_rl/environments/games/sliding_puzzle.py` + `examples/run_grpo_sliding_puzzle.py`) is the canonical game environment example in NeMo RL. It demonstrates:

- `SlidingPuzzleConfig` / `SlidingPuzzleMetadata` TypedDicts
- `SlidingPuzzleRunner.process_turn()` with `<action>` tag parsing
- `@ray.remote class SlidingPuzzleEnv(EnvironmentInterface)` with `step()` and `global_post_process_and_metrics()`
- `IterablePuzzleDataset` for procedural prompt generation
- `setup_puzzle_data()` for direct environment instantiation (bypassing `setup_response_data()`)
- Config at `examples/configs/grpo_sliding_puzzle.yaml` with `max_rollout_turns: 50`

The Wordle environment follows this exact structure, with the main differences being the game logic (word guessing vs tile sliding) and the reward function (efficiency-based scoring vs binary win/lose).

---

## Checklist for New Game Environments

1. Define `Config(TypedDict)` and `Metadata(TypedDict)`
2. Implement a `Runner` class with `process_turn(message_log, metadata)` returning `(observation, reward, terminated, next_stop_strings, next_metadata, answers)`
3. Implement a `@ray.remote` class extending `EnvironmentInterface` with `step()` and `global_post_process_and_metrics()`
4. Register via `ENV_REGISTRY` or `register_env()`
5. Create an `IterableDataset` that generates prompts with `extra_env_info` metadata and `stop_strings`
6. Write a `setup_*_data()` function that instantiates the env and datasets
7. Write an entry-point script (or add to an existing one)
8. Create a YAML config with `env.<name>.cfg`, `grpo.max_rollout_turns`, and `data` sections

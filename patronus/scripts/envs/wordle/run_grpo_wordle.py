"""Entry-point for GRPO training on the Wordle environment.

Follows the pattern of examples/run_grpo_sliding_puzzle.py.
Usage:
    uv run python patronus/scripts/envs/wordle/run_grpo_wordle.py \
        --config patronus/scripts/envs/wordle/configs/grpo_wordle.yaml
"""

import argparse
import itertools
import os
import pprint
from typing import Any, Iterator

from omegaconf import OmegaConf
from torch.utils.data import IterableDataset
from transformers import AutoTokenizer

# Import from the co-located environment module
from wordle_env import (
    WordleEnv,
    WordleGameLogic,
)

from nemo_rl.algorithms.grpo import MasterConfig, grpo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer, set_seed
from nemo_rl.data.interfaces import DatumSpec, LLMMessageLogType
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)
from nemo_rl.utils.logger import get_next_experiment_dir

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


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run GRPO training on Wordle")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file",
    )
    args, overrides = parser.parse_known_args()
    return args, overrides


def generate_wordle_datum(
    tokenizer,
    words: list[str],
    max_attempts: int,
    task_name: str,
    idx: int,
    add_system_prompt: bool,
) -> DatumSpec:
    """Generate a single Wordle training datum (prompt + metadata)."""
    metadata = WordleGameLogic.generate(words, max_attempts)
    secret_word = metadata["secret_word"]

    user_content = (
        "Let's play Wordle! I'm thinking of a 5-letter word.\n"
        f"You have {max_attempts} attempts to guess it.\n"
        "After each guess I'll tell you which letters are correct (green), "
        "present but misplaced (yellow), or absent (white).\n\n"
        "Submit your guess inside <guess></guess> tags, e.g. <guess>crane</guess>\n"
        "Good luck!"
    )

    messages: list[dict[str, str]] = []
    if add_system_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": user_content})

    initial_prompt_content = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        add_special_tokens=False,
    ).strip()

    tokenized_prompt = tokenizer(
        initial_prompt_content, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0]

    message_log: LLMMessageLogType = [
        {
            "role": "user",
            "content": initial_prompt_content,
            "token_ids": tokenized_prompt,
        }
    ]

    datum: DatumSpec = {
        "message_log": message_log,
        "length": len(tokenized_prompt),
        "extra_env_info": metadata,
        "loss_multiplier": 1.0,
        "idx": idx,
        "task_name": task_name,
        "stop_strings": ["</guess>"],
    }
    return datum


class IterableWordleDataset(IterableDataset):
    """Infinite dataset that generates fresh Wordle prompts."""

    def __init__(
        self,
        tokenizer,
        words: list[str],
        max_attempts: int,
        task_name: str,
        add_system_prompt: bool,
        length: int,
    ):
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


def setup_wordle_data(
    tokenizer: AutoTokenizer,
    env_cfg: dict[str, Any],
    task_name: str,
    length: int,
    val_length: int,
    add_system_prompt: bool,
) -> tuple[IterableDataset, IterableDataset | None, dict, dict]:
    """Set up Wordle datasets and environment actors."""
    print("Setting up Wordle iterable data and environment...")
    env_config = env_cfg[task_name]

    print(f"Instantiating environment for task '{task_name}'...")
    env = WordleEnv.options(num_gpus=0).remote(cfg=dict(env_config["cfg"]))
    task_to_env = {task_name: env}
    print(f"Environment '{task_name}' created.")

    # Load word list once for datum generation
    cfg = env_config["cfg"]
    words_path = cfg["words_bank_path"]
    words = WordleGameLogic.load_words(words_path)
    max_attempts = cfg["max_attempts"]

    print("Creating Wordle training dataset...")
    training_dataset = IterableWordleDataset(
        tokenizer=tokenizer,
        words=words,
        max_attempts=max_attempts,
        task_name=task_name,
        add_system_prompt=add_system_prompt,
        length=length,
    )

    print("Creating Wordle validation dataset...")
    validation_dataset = IterableWordleDataset(
        tokenizer=tokenizer,
        words=words,
        max_attempts=max_attempts,
        task_name=task_name,
        add_system_prompt=add_system_prompt,
        length=val_length,
    )
    val_task_to_env = task_to_env

    return training_dataset, validation_dataset, task_to_env, val_task_to_env


def main():
    """Main entry point."""
    register_omegaconf_resolvers()
    args, overrides = parse_args()

    if not args.config:
        args.config = os.path.join(
            os.path.dirname(__file__),
            "configs",
            "grpo_wordle.yaml",
        )

    config = load_config(args.config)
    print(f"Loaded configuration from: {args.config}")

    if overrides:
        print(f"Overrides: {overrides}")
        config = parse_hydra_overrides(config, overrides)

    config: MasterConfig = OmegaConf.to_container(config, resolve=True)
    print("Applied CLI overrides")

    print("Final config:")
    pprint.pprint(config)

    config["logger"]["log_dir"] = get_next_experiment_dir(config["logger"]["log_dir"])
    print(f"Using log directory: {config['logger']['log_dir']}")
    if config["checkpointing"]["enabled"]:
        print(
            f"Using checkpoint directory: {config['checkpointing']['checkpoint_dir']}"
        )

    init_ray()
    set_seed(config["grpo"]["seed"])

    tokenizer = get_tokenizer(config["policy"]["tokenizer"])
    config["policy"]["generation"] = configure_generation_config(
        config["policy"]["generation"], tokenizer
    )

    ds_length = (
        config["grpo"]["num_prompts_per_step"]
        * config["grpo"]["num_generations_per_prompt"]
        * config["grpo"]["max_num_steps"]
    )
    dataset, val_dataset, task_to_env, val_task_to_env = setup_wordle_data(
        tokenizer=tokenizer,
        env_cfg=config["env"],
        task_name="wordle",
        length=ds_length,
        val_length=config["grpo"]["max_val_samples"],
        add_system_prompt=config["data"]["add_system_prompt"],
    )

    (
        policy,
        policy_generation,
        cluster,
        dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        grpo_state,
        master_config,
    ) = setup(config, tokenizer, dataset, val_dataset)

    grpo_train(
        policy,
        policy_generation,
        dataloader,
        val_dataloader,
        tokenizer,
        loss_fn,
        task_to_env,
        val_task_to_env,
        logger,
        checkpointer,
        grpo_state,
        master_config,
    )


if __name__ == "__main__":
    main()

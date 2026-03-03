"""Wordle environment for NeMo RL multi-turn GRPO training.

Adapted from patronus-gym Wordle (envs/wordle/wordle_core/) and structured
after nemo_rl/environments/games/sliding_puzzle.py.
"""

import os
import random
from typing import Optional, TypedDict

import ray
import torch

from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.interfaces import (
    EnvironmentInterface,
    EnvironmentReturn,
)

# ---------------------------------------------------------------------------
# Reward table — calibrated against optimal Wordle play (~3.42 avg guesses).
# Source: patronus-gym/envs/wordle/wordle_core/rewards.py
# ---------------------------------------------------------------------------
GAME_SCORE_TABLE: dict[int, float] = {
    1: 0.5,   # Pure luck, no skill signal
    2: 0.8,   # Impressive but partly lucky
    3: 1.0,   # Near-optimal play
    4: 0.7,   # Solid but below optimal
    5: 0.4,   # Scraped by
    6: 0.2,   # Barely made it
}


# ---------------------------------------------------------------------------
# Config / Metadata TypedDicts
# ---------------------------------------------------------------------------
class WordleEnvConfig(TypedDict):
    words_bank_path: str
    max_attempts: int


class WordleMetadata(TypedDict):
    secret_word: str
    guesses: list[str]
    max_attempts: int


# ---------------------------------------------------------------------------
# Game logic (pure / static — no state mutation)
# ---------------------------------------------------------------------------
class WordleGameLogic:
    """Static helpers for Wordle mechanics."""

    @staticmethod
    def load_words(path: str) -> list[str]:
        """Load the word bank from a text file (one word per line)."""
        with open(path) as f:
            return [w.strip().lower() for w in f if w.strip()]

    @staticmethod
    def generate(words: list[str], max_attempts: int) -> WordleMetadata:
        """Create a fresh game — pick a random secret word."""
        secret = random.choice(words)
        return WordleMetadata(
            secret_word=secret,
            guesses=[],
            max_attempts=max_attempts,
        )

    @staticmethod
    def get_feedback(guess: str, secret: str) -> str:
        """Return per-letter feedback lines (green/yellow/white squares).

        Handles duplicate letters correctly: exact matches consume the letter
        first, then wrong-position matches use remaining counts.
        """
        guess = guess.lower()
        secret = secret.lower()
        n = len(secret)

        result = [""] * n
        secret_counts: dict[str, int] = {}
        for ch in secret:
            secret_counts[ch] = secret_counts.get(ch, 0) + 1

        # Pass 1 — exact matches
        for i in range(n):
            if guess[i] == secret[i]:
                result[i] = "correct"
                secret_counts[guess[i]] -= 1

        # Pass 2 — wrong-position / miss
        for i in range(n):
            if result[i]:
                continue
            if guess[i] in secret_counts and secret_counts[guess[i]] > 0:
                result[i] = "present"
                secret_counts[guess[i]] -= 1
            else:
                result[i] = "absent"

        emoji = {"correct": "green", "present": "yellow", "absent": "white"}
        lines = [f"{guess[i]} - {emoji[result[i]]}" for i in range(n)]
        return "\n".join(lines)

    @staticmethod
    def is_valid_word(word: str, words_set: set[str]) -> bool:
        return word.lower() in words_set


# ---------------------------------------------------------------------------
# Turn runner — parses LLM output, applies game logic, returns 6-tuple
# ---------------------------------------------------------------------------
class WordleRunner:
    def __init__(self, words_set: set[str]):
        self.words_set = words_set

    @staticmethod
    def _parse_guess(text: str) -> Optional[str]:
        """Extract the word inside <guess>WORD</guess> tags (last occurrence)."""
        tag_open = "<guess>"
        tag_close = "</guess>"
        text_lower = text.lower()

        start = text_lower.rfind(tag_open)
        if start == -1:
            return None
        end = text_lower.find(tag_close, start + len(tag_open))
        if end == -1:
            return None
        return text[start + len(tag_open) : end].strip().lower()

    def process_turn(
        self,
        message_log: LLMMessageLogType,
        metadata: WordleMetadata,
    ) -> tuple[
        dict[str, str],
        float,
        bool,
        Optional[list[str]],
        Optional[WordleMetadata],
        Optional[list[str]],
    ]:
        """Process a single Wordle turn. Returns the standard 6-tuple:

        (observation, reward, terminated, next_stop_strings, next_metadata, answers)
        """
        secret_word = metadata["secret_word"]
        guesses = list(metadata["guesses"])  # copy
        max_attempts = metadata["max_attempts"]

        # Default values
        reward = 0.0
        terminated = False
        next_stop_strings: Optional[list[str]] = ["</guess>"]
        next_metadata: Optional[WordleMetadata] = None
        answers: Optional[list[str]] = None

        # --- already exhausted attempts (safety check) ---
        if len(guesses) >= max_attempts:
            obs_content = (
                f"<environment>Game over. You used all {max_attempts} attempts. "
                f"The word was: {secret_word.upper()}</environment>\n"
            )
            return (
                {"role": "environment", "content": obs_content},
                0.0,
                True,
                None,
                None,
                None,
            )

        # --- parse the assistant's last message ---
        last_text = ""
        if message_log and message_log[-1]["role"] == "assistant":
            last_text = message_log[-1]["content"].strip()

        guess = self._parse_guess(last_text)

        # No valid tag found
        if guess is None:
            obs_content = (
                "<environment>Invalid format. "
                "Please submit your guess inside <guess></guess> tags, e.g. <guess>crane</guess></environment>\n"
            )
            # terminate — don't let the model loop forever on bad format
            return (
                {"role": "environment", "content": obs_content},
                0.0,
                True,
                None,
                None,
                None,
            )

        # Not a real 5-letter word
        if not WordleGameLogic.is_valid_word(guess, self.words_set):
            obs_content = (
                f"<environment>'{guess}' is not in the word list. "
                "Try a valid 5-letter English word.</environment>\n"
            )
            # Don't count invalid guesses — let the model retry
            next_metadata = WordleMetadata(
                secret_word=secret_word,
                guesses=guesses,
                max_attempts=max_attempts,
            )
            return (
                {"role": "environment", "content": obs_content},
                0.0,
                False,
                next_stop_strings,
                next_metadata,
                None,
            )

        # --- valid guess — record it ---
        guesses.append(guess)
        attempt_num = len(guesses)

        # Correct guess — won!
        if guess == secret_word:
            reward = GAME_SCORE_TABLE.get(attempt_num, 0.2)
            terminated = True
            obs_content = (
                f"<environment>Correct! The word was {secret_word.upper()}. "
                f"Solved in {attempt_num}/{max_attempts} attempts.</environment>\n"
            )
            return (
                {"role": "environment", "content": obs_content},
                reward,
                terminated,
                None,
                None,
                [secret_word],
            )

        # Wrong guess — build feedback
        feedback = WordleGameLogic.get_feedback(guess, secret_word)

        # Check if out of attempts after this guess
        if attempt_num >= max_attempts:
            terminated = True
            reward = 0.0
            obs_content = (
                f"<environment>Attempt {attempt_num}/{max_attempts}:\n{feedback}\n\n"
                f"Game over! The word was: {secret_word.upper()}</environment>\n"
            )
            return (
                {"role": "environment", "content": obs_content},
                reward,
                terminated,
                None,
                None,
                None,
            )

        # Game continues
        remaining = max_attempts - attempt_num
        obs_content = (
            f"<environment>Attempt {attempt_num}/{max_attempts}:\n{feedback}\n\n"
            f"{remaining} attempt{'s' if remaining != 1 else ''} remaining.</environment>\n"
        )
        next_metadata = WordleMetadata(
            secret_word=secret_word,
            guesses=guesses,
            max_attempts=max_attempts,
        )
        return (
            {"role": "environment", "content": obs_content},
            reward,
            terminated,
            next_stop_strings,
            next_metadata,
            None,
        )


# ---------------------------------------------------------------------------
# Ray actor — the NeMo RL environment
# ---------------------------------------------------------------------------
@ray.remote  # pragma: no cover
class WordleEnv(EnvironmentInterface[WordleMetadata]):
    """Wordle environment (Ray Actor)."""

    def __init__(self, cfg: Optional[WordleEnvConfig] = None):
        cfg = cfg or {}
        words_path = cfg.get(
            "words_bank_path",
            os.path.join(os.path.dirname(__file__), "words.txt"),
        )
        self.words = WordleGameLogic.load_words(words_path)
        self.words_set = set(self.words)
        self.max_attempts = cfg.get("max_attempts", 6)
        self.runner = WordleRunner(self.words_set)

    def step(
        self,
        message_log_batch: list[LLMMessageLogType],
        metadata: list[WordleMetadata],
    ) -> EnvironmentReturn[WordleMetadata]:
        """Process a batch of Wordle interactions."""
        results = [
            self.runner.process_turn(log, meta)
            for log, meta in zip(message_log_batch, metadata)
        ]

        observations = []
        rewards = []
        terminateds = []
        all_stop_strings = []
        all_next_metadata = []
        all_answers = []

        for obs, rew, term, stops, meta, answ in results:
            observations.append(obs)
            rewards.append(rew)
            terminateds.append(term)
            all_stop_strings.append(stops)
            all_next_metadata.append(meta)
            all_answers.append(answ)

        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        terminated_tensor = torch.tensor(terminateds, dtype=torch.bool)

        return EnvironmentReturn(
            observations=observations,
            metadata=all_next_metadata,
            next_stop_strings=all_stop_strings,
            rewards=rewards_tensor,
            terminateds=terminated_tensor,
            answers=all_answers,
        )

    def shutdown(self):
        pass

    def global_post_process_and_metrics(
        self, batch: BatchedDataDict
    ) -> tuple[BatchedDataDict, dict]:
        """Compute Wordle-specific metrics after all rollouts."""
        final_rewards = batch.get(
            "total_reward", torch.tensor([0.0] * len(batch["idx"]))
        )
        win_rate = (
            (final_rewards > 0.0).float().mean().item()
            if len(final_rewards) > 0
            else 0.0
        )
        avg_reward = (
            final_rewards.float().mean().item()
            if len(final_rewards) > 0
            else 0.0
        )
        return batch, {
            "wordle_win_rate": win_rate,
            "wordle_avg_reward": avg_reward,
        }

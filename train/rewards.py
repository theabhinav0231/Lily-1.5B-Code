"""
Smoldataenv/train/rewards.py

TRL GRPOTrainer reward functions backed by DaytonaSandboxPool.
Caches rollout results per batch so all 3 reward functions share ONE
parallel Daytona execution per training step.
"""

from __future__ import annotations

from typing import Any

from env.daytona_runner import DaytonaSandboxPool
from env.rollout import rollout_batch

# Dataset columns that TRL forwards as **kwargs to every reward function
_ROW_KEYS = ("answer", "reward_mode", "atol", "rtol", "bucket_prefix")


class RewardEvaluator:
    """
    Wraps a pre-warmed DaytonaSandboxPool and exposes TRL-compatible reward
    functions with automatic per-batch caching.
    """

    def __init__(self, pool: DaytonaSandboxPool):
        self.pool = pool
        # Hold the actual `completions` list reference (NOT id(completions)) so
        # Python cannot recycle the memory address and cause a stale cache hit.
        self._last_completions: object = None
        self._last_results: list[dict[str, Any]] = []

    def _evaluate_once(self, completions: list, **columns) -> list[dict[str, Any]]:
        """Run rollout_batch() once for this GRPO batch and cache the results."""
        if self._last_completions is not completions:
            # Reconstruct one dict per completion from TRL's column lists
            rows = [
                {k: columns[k][i] for k in _ROW_KEYS}
                for i in range(len(completions))
            ]
            self._last_results = rollout_batch(self.pool, rows, completions)
            self._last_completions = completions
        return self._last_results

    def build_reward_funcs(self) -> list:
        """
        Return the 3 named reward functions expected by TRL's GRPOTrainer:
          [reward_correct, reward_format, reward_ran]
        Their `__name__` becomes the metric name in Weights & Biases!
        """

        def reward_correct(completions: list, **columns) -> list[float | None]:
            """
            Primary verifiable accuracy reward (weight = 1.0):
              - 1.0  -> printed answer matched gold under official grader.py
              - 0.0  -> wrong answer, crash, timeout, or syntax error
              - None -> Daytona infra died (TRL converts None -> NaN and drops it
                        from the group baseline instead of blaming the model)
            """
            return [r["reward"] for r in self._evaluate_once(completions, **columns)]

        def reward_format(completions: list, **columns) -> list[float]:
            """
            Diagnostic metric (weight = 0.0 by default):
            1.0 if the completion wrapped code in a ```python block, else 0.0.
            """
            return [r["format"] for r in self._evaluate_once(completions, **columns)]

        def reward_ran(completions: list, **columns) -> list[float]:
            """
            Diagnostic metric (weight = 0.0 by default):
            1.0 if the script executed without crashing AND printed a non-empty line.
            """
            return [r["ran"] for r in self._evaluate_once(completions, **columns)]

        return [reward_correct, reward_format, reward_ran]
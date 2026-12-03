"""
Smoldataenv/train/mt_rewards.py

Multi-turn GRPO reward functions for `FineEnvs/SmolDataEnvs` bash tool-calling agents.

How this integrates with TRL 1.19 `GRPOTrainer(rollout_func=...)`:
  - `env/mt_rollout.py` executes the multi-turn bash episode in Daytona, reads
    `{rollout_dir}/answer.txt`, cleans up `/tmp/rollout_*`, and returns extra
    fields (`mt_prediction`, `mt_submitted_file`, `mt_tool_calls`,
    `mt_tool_successes`, `mt_turns`, `mt_sandbox_failed`).
  - TRL 1.19 merges those extra fields onto each batch row and forwards them
    alongside the dataset columns (`answer`, `reward_mode`, `atol`, `rtol`)
    as `**kwargs` to every reward function!
  - Therefore, ALL 5 reward functions score in microseconds with ZERO redundant
    Daytona executions.

Critical TRL 1.19 infra-failure rule:
  - In TRL 1.19, a completion is marked unscorable (`unscorable_mask=True`,
    excluded from GRPO group baseline + zero advantage) ONLY when EVERY reward
    function returns `None` for that index.
  - Therefore, whenever `mt_sandbox_failed[i]` is True, ALL 5 reward functions
    return `None` for index `i` so dead Daytona containers never corrupt policy
    gradients!
"""

from __future__ import annotations

from typing import Any, Optional

from env.rollout import grade_prediction, looks_like_a_command


def _is_valid_submission(pred: str, submitted: bool) -> bool:
    """True if `/workdir/answer.txt` contained a non-empty, non-command answer."""
    return bool(submitted) and bool(pred and pred.strip()) and not looks_like_a_command(pred)


def score_mt_prediction(row: dict[str, Any], prediction: str, submitted: bool, sandbox_failed: bool) -> Optional[float]:
    """
    Deterministic single-rollout grader used by both `mt_rewards.py` and `eval_mt_pass1.py`.
      - Returns `None` if Daytona infra failed.
      - Returns `0.0` if nothing valid was written to `/workdir/answer.txt`.
      - Otherwise scores with SmolDataEnvs' official `grader.py`.
    """
    if sandbox_failed:
        return None
    if not _is_valid_submission(prediction, submitted):
        return 0.0
    return grade_prediction(row, prediction.strip())


def build_mt_reward_funcs(max_turns: int = 5) -> list:
    """
    Return the 5 named multi-turn reward functions for TRL `GRPOTrainer`:
      1. `reward_correct`           (primary verifiable accuracy, default weight 1.0)
      2. `reward_submitted_file`    (wrote valid `/workdir/answer.txt`, default weight 0.0)
      3. `reward_tool_used`         (invoked >=1 valid `bash` tool call, default weight 0.0)
      4. `reward_tool_success_rate` (fraction of bash calls exiting rc=0, default weight 0.0)
      5. `reward_turn_efficiency`   (correctness-gated turn efficiency, default weight 0.0)

    Every function's `__name__` is automatically logged to Weights & Biases as
    `rewards/<name>/mean` and `rewards/<name>/std`.
    """
    denom_turns = max(1, int(max_turns))

    def _grade_batch(kwargs: dict[str, Any], n: int) -> list[Optional[float]]:
        preds = kwargs.get("mt_prediction", [""] * n)
        submitted = kwargs.get("mt_submitted_file", [False] * n)
        failed = kwargs.get("mt_sandbox_failed", [False] * n)
        answers = kwargs["answer"]
        reward_modes = kwargs["reward_mode"]
        atols = kwargs["atol"]
        rtols = kwargs["rtol"]

        scores: list[Optional[float]] = []
        for i in range(n):
            row = {
                "answer": answers[i],
                "reward_mode": reward_modes[i],
                "atol": atols[i],
                "rtol": rtols[i],
            }
            scores.append(score_mt_prediction(row, preds[i], submitted[i], failed[i]))
        return scores

    def reward_correct(completions: list, **kwargs) -> list[Optional[float]]:
        """
        Primary verifiable accuracy reward (default weight = 1.0):
          - 1.0  -> `/workdir/answer.txt` matched gold under official `grader.py`
          - 0.0  -> wrong answer, missing file, or command-shaped answer
          - None -> Daytona sandbox failed (dropped from GRPO baseline)
        """
        return _grade_batch(kwargs, len(completions))

    def reward_submitted_file(completions: list, **kwargs) -> list[Optional[float]]:
        """
        File-submission compliance reward (default weight = 0.0; logged to W&B):
          - 1.0 if `/workdir/answer.txt` was written with a clean, non-command value
          - 0.0 otherwise
          - None on Daytona infra failure
        """
        n = len(completions)
        preds = kwargs.get("mt_prediction", [""] * n)
        submitted = kwargs.get("mt_submitted_file", [False] * n)
        failed = kwargs.get("mt_sandbox_failed", [False] * n)
        return [
            None if failed[i] else (1.0 if _is_valid_submission(preds[i], submitted[i]) else 0.0)
            for i in range(n)
        ]

    def reward_tool_used(completions: list, **kwargs) -> list[Optional[float]]:
        """
        Tool-calling adherence diagnostic (default weight = 0.0; logged to W&B):
          - 1.0 if the agent emitted at least one valid `bash` `<tool_call>`
          - 0.0 if it answered without ever calling `bash`
          - None on Daytona infra failure
        """
        n = len(completions)
        calls = kwargs.get("mt_tool_calls", [0] * n)
        failed = kwargs.get("mt_sandbox_failed", [False] * n)
        return [
            None if failed[i] else (1.0 if calls[i] > 0 else 0.0)
            for i in range(n)
        ]

    def reward_tool_success_rate(completions: list, **kwargs) -> list[Optional[float]]:
        """
        Multi-turn execution health metric (replaces single-turn `reward_ran`):
          - Fraction of executed `bash` calls returning exit_code == 0 (`0.0` if 0 calls)
          - None on Daytona infra failure
        """
        n = len(completions)
        calls = kwargs.get("mt_tool_calls", [0] * n)
        successes = kwargs.get("mt_tool_successes", [0] * n)
        failed = kwargs.get("mt_sandbox_failed", [False] * n)
        out: list[Optional[float]] = []
        for i in range(n):
            if failed[i]:
                out.append(None)
            elif calls[i] <= 0:
                out.append(0.0)
            else:
                out.append(min(1.0, float(successes[i]) / float(calls[i])))
        return out

    def reward_turn_efficiency(completions: list, **kwargs) -> list[Optional[float]]:
        """
        Correctness-gated turn efficiency metric (default weight = 0.0; logged to W&B):
          - When `reward_correct == 1.0`: `(max_turns - turns_used + 1) / max_turns` in (0, 1]
          - When wrong (`0.0`): `0.0` (prevents early-stopping reward hacking!)
          - None on Daytona infra failure
        """
        n = len(completions)
        turns = kwargs.get("mt_turns", [denom_turns] * n)
        correctness = _grade_batch(kwargs, n)
        out: list[Optional[float]] = []
        for i in range(n):
            c = correctness[i]
            if c is None:
                out.append(None)
            elif c <= 0.0:
                out.append(0.0)
            else:
                t = max(1, min(denom_turns, int(turns[i])))
                out.append(float(denom_turns - t + 1) / float(denom_turns))
        return out

    return [
        reward_correct,
        reward_submitted_file,
        reward_tool_used,
        reward_tool_success_rate,
        reward_turn_efficiency,
    ]

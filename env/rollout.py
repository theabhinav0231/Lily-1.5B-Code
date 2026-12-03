"""
Smoldataenv/env/rollout.py

Single-turn RL rollout & deterministic grading for SmolDataEnv.
Connects prompts.py + daytona_runner.py + FineEnvs/SmolDataEnvs official grader.py.
"""

from __future__ import annotations

import re
from typing import Any

from env.data_loader import load_official_grader
from env.daytona_runner import (
    DaytonaSandboxPool,
    DaytonaSandboxRunner,
    SandboxUnavailable,
)
from env.prompts import extract_code, has_code_fence


# 1. Output Parsing & Anti-Reward-Hacking Guards
# Blocks shell-command-shaped outputs (e.g. `echo 2.14 > answer.txt` or pipes)
_COMMAND_SHAPED_RE = re.compile(
    r"(^|\s)(echo|printf|cat|python3?|bash|sh|tee|awk|sed)\b|\|{1,2}\s*\S+|\S\s*>{1,2}\s*\S+|\$\(|`"
)

def looks_like_a_command(answer: str) -> bool:
    """
    Return True if the printed answer is actually a shell command, not a value.
    """
    return bool(answer) and bool(_COMMAND_SHAPED_RE.search(answer.strip()))

def last_line(stdout: str) -> str:
    """
    Extract the final non-empty line printed by the model's script.
    Anything printed earlier is treated as scratch/inspection output.
    """
    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""

def grade_prediction(row: dict, prediction: str) -> float:
    """
    Score `prediction` against `row['answer']` using SmolDataEnvs' official grader.py.
    Returns 1.0 (correct) or 0.0 (wrong).
    """
    if not prediction:
        return 0.0

    grader_mod = load_official_grader()
    result = grader_mod.grade(
        row["answer"],
        prediction,
        reward_mode=row["reward_mode"],
        abs_tol=row["atol"],
        rel_tol=row["rtol"],
    )
    
    return float(result.reward)

def _score_execution(
        row: dict,
        fmt_ok: float,
        exec_result: tuple[str, str] | SandboxUnavailable,
) -> dict[str, Any]:
    """
    Turn a Daytona execution result into a standardized rollout dict.
    """
    # Infrastructure failure -> reward=None (TRL turns None into NaN and drops it
    # from the GRPO group baseline so the model isn't punished for a dead contianer).
    if isinstance(exec_result, SandboxUnavailable):
        return {
            "reward": None,
            "format": fmt_ok,
            "ran": 0.0,
            "prediction": "",
            "stderr": f"Sandbox: {exec_result}",
        }

    stdout, stderr = exec_result
    prediction = last_line(stdout)

    if looks_like_a_command(prediction):
        return {
            "reward": 0.0,
            "format": fmt_ok,
            "ran": 1.0,
            "prediction": prediction,
            "stderr": "rejected: answer looks like a shell command",
        }

    return {
        "reward": grade_prediction(row, prediction),
        "format": fmt_ok,
        # `ran` requires non-empty printed output (NOT just "no traceback"),
        # preventing empty-script reward hacking.
        "ran": 1.0 if prediction else 0.0,
        "prediction": prediction,
        "stderr": (stderr or "")[-400:],
    }


# 2. Single-Completion & Parallel-Batch Rollouts
def rollout_one(
    runner: DaytonaSandboxRunner,
    row: dict,
    completion: str | list[dict],
) -> dict[str, Any]:
    """
    Execute and grade ONE completion using a single DaytonaSandboxRunner.
    Used by smoke tests and simple sequential evaluation.
    """
    fmt_ok = 1.0 if has_code_fence(completion) else 0.0
    code = extract_code(completion)

    # Fast local pre-filter: reject empty or invalid Python before touching Daytona
    if not code:
        return {"reward": 0.0, "format": fmt_ok, "ran": 0.0, "prediction": "", "stderr": "empty code"}
    try:
        compile(code, "<rollout>", "exec")
    except SyntaxError as exc:
        return {"reward": 0.0, "format": fmt_ok, "ran": 0.0, "prediction": "", "stderr": f"syntax: {exc}"}

    try:
        exec_res: tuple[str, str] | SandboxUnavailable = runner.run(row["bucket_prefix"], code)
    except SandboxUnavailable as exc:
        exec_res = exc

    return _score_execution(row, fmt_ok, exec_res)


def rollout_batch(
    pool: DaytonaSandboxPool,
    rows: list[dict],
    completions: list[str | list[dict]],
) -> list[dict[str, Any]]:
    """
    Execute and grade a full GRPO batch in parallel using DaytonaSandboxPool.

    Key optimization:
      1. Locally `compile()` every completion first — broken syntax scores 0.0
         instantly and never consumes a Daytona worker slot.
      2. Send only valid Python scripts to `pool.run_batch(...)`, which stages
         each task's CSV once and runs all 8 generations concurrently.
      3. Grade every output and return results in the exact original batch order.
    """
    n = len(completions)
    results: list[dict[str, Any] | None] = [None] * n

    # Collect only syntactically valid completions for Daytona execution
    to_run_indices: list[int] = []
    to_run_items: list[tuple[str, str]] = []
    to_run_fmt: list[float] = []

    for i, (row, comp) in enumerate(zip(rows, completions)):
        fmt_ok = 1.0 if has_code_fence(comp) else 0.0
        code = extract_code(comp)

        if not code:
            results[i] = {"reward": 0.0, "format": fmt_ok, "ran": 0.0, "prediction": "", "stderr": "empty code"}
            continue

        try:
            compile(code, "<rollout>", "exec")
        except SyntaxError as exc:
            results[i] = {"reward": 0.0, "format": fmt_ok, "ran": 0.0, "prediction": "", "stderr": f"syntax: {exc}"}
            continue

        to_run_indices.append(i)
        to_run_items.append((row["bucket_prefix"], code))
        to_run_fmt.append(fmt_ok)

    # Execute all valid scripts concurrently across the pre-warmed Daytona pool
    if to_run_items:
        exec_outputs = pool.run_batch(to_run_items)
        for idx, fmt_ok, exec_res in zip(to_run_indices, to_run_fmt, exec_outputs):
            results[idx] = _score_execution(rows[idx], fmt_ok, exec_res)

    return results  # type: ignore[return-value]
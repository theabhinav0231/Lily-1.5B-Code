"""
Smoldataenv/env/mt_rollout.py

Batched multi-turn tool-calling rollout engine for SmolDataEnv.
Used by BOTH:
  - Stage 2 Multi-Turn GRPO (`train/train_mt_grpo.py`, via TRL 1.19 `rollout_func`)
  - Multi-Turn Evaluation (`eval/eval_mt_pass1.py`, greedy decoding)

Key properties:
  1. Generates all active rollouts in parallel per turn via a pluggable `generate_fn`
     (colocated vLLM in GRPO, standalone vLLM in eval, or a mock in unit tests).
  2. Executes all active `bash` tool calls concurrently across `DaytonaSandboxPool`
     with per-rollout `/tmp/rollout_<uuid>` workdir isolation.
  3. Tracks exact per-token `env_mask` (`1` = model tokens, `0` = sandbox tool output)
     so GRPO never backpropagates policy loss or IS-ratio mismatch on bash stdout!
  4. Reads `{rollout_dir}/answer.txt` at episode end and always cleans up `/tmp/rollout_*`.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from env.daytona_runner import DaytonaSandboxPool, SandboxUnavailable, make_rollout_dir
from env.mt_prompts import (
    BASH_TOOL_SCHEMA,
    format_qwen_tool_response_turn,
    format_tool_observation,
    parse_bash_tool_calls,
)

# Signature of per-turn generation backend:
#   (list_of_prompt_token_id_lists, max_tokens_for_this_turn)
#     -> (list_of_generated_token_id_lists, list_of_per_token_logprob_lists)
GenerateTurnFn = Callable[
    [list[list[int]], int],
    tuple[list[list[int]], list[list[float | None]]],
]


def render_mt_prompt_ids(
    tokenizer,
    prompts: list[list[dict[str, Any]]],
    tools: list[dict[str, Any]] = BASH_TOOL_SCHEMA,
) -> list[list[int]]:
    """
    Apply the tokenizer's native chat template with `tools` and encode to token IDs.
    """
    prompt_ids: list[list[int]] = []
    for messages in prompts:
        rendered = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        prompt_ids.append(ids)
    return prompt_ids


def run_mt_episodes(
    prompts: list[list[dict[str, Any]]],
    bucket_prefixes: list[str],
    tokenizer,
    pool: DaytonaSandboxPool,
    generate_fn: GenerateTurnFn,
    max_turns: int = 5,
    max_tokens_per_turn: int = 512,
    max_completion_length: int = 2048,
    max_tool_output_chars: int = 2500,
    tools: list[dict[str, Any]] = BASH_TOOL_SCHEMA,
    record_transcripts: bool = False,
) -> dict[str, Any]:
    """
    Execute a batch of multi-turn `bash` tool-calling episodes synchronously in lockstep.

    Returns a dict directly compatible with TRL 1.19's `GRPOTrainer(rollout_func=...)`:
      - Required keys: `prompt_ids`, `completion_ids`, `logprobs`
      - Mask key popped by TRL: `env_mask` (`1` for model tokens, `0` for tool outputs)
      - Extra fields forwarded by TRL as `**kwargs` to all reward functions:
          * `mt_prediction`: list[str]
          * `mt_submitted_file`: list[bool]
          * `mt_tool_calls`: list[int]
          * `mt_tool_successes`: list[int]
          * `mt_tool_errors`: list[int]
          * `mt_turns`: list[int]
          * `mt_sandbox_failed`: list[bool]
          * (optional when `record_transcripts=True`) `mt_transcripts`: list[list[dict]]
    """
    n = len(prompts)
    if n != len(bucket_prefixes):
        raise ValueError(f"prompts ({n}) and bucket_prefixes ({len(bucket_prefixes)}) length mismatch.")

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define `eos_token_id` for multi-turn rollouts.")

    # 1. Tokenize initial prompts with Qwen2.5 native tool schema
    prompt_ids: list[list[int]] = render_mt_prompt_ids(tokenizer, prompts, tools=tools)

    # 2. Initialize per-rollout state
    completion_ids: list[list[int]] = [[] for _ in range(n)]
    logprobs: list[list[float | None]] = [[] for _ in range(n)]
    env_mask: list[list[int]] = [[] for _ in range(n)]

    rollout_dirs: list[str] = [make_rollout_dir() for _ in range(n)]
    done: list[bool] = [False] * n
    touched_sandbox: list[bool] = [False] * n
    sandbox_failed: list[bool] = [False] * n

    turns_used: list[int] = [0] * n
    tool_calls_count: list[int] = [0] * n
    tool_success_count: list[int] = [0] * n
    tool_error_count: list[int] = [0] * n
    transcripts: list[list[dict[str, Any]]] = [[] for _ in range(n)]

    # Pin each unique task prefix to one sandbox for the entire episode
    prefix_to_runner = pool.assign_prefixes(bucket_prefixes)

    try:
        for turn in range(max_turns):
            active: list[int] = []
            active_budgets: list[int] = []
            for i in range(n):
                if done[i]:
                    continue
                rem = max_completion_length - len(completion_ids[i])
                if rem <= 0:
                    done[i] = True
                    continue
                active.append(i)
                active_budgets.append(min(max_tokens_per_turn, rem))

            if not active:
                break

            # Build full token context (initial prompt + trajectory so far) for every active rollout
            active_inputs = [prompt_ids[i] + completion_ids[i] for i in active]
            turn_max_tokens = max(active_budgets)

            # Generate assistant turn in one batched vLLM call
            gen_ids_list, gen_lps_list = generate_fn(active_inputs, turn_max_tokens)

            # Parse tool calls from generated turns
            bash_batch_indices: list[int] = []
            bash_batch_items: list[tuple[str, str, str]] = []
            bash_ended_with_eos: dict[int, bool] = {}
            malformed_feedback_indices: list[tuple[int, bool]] = []

            for i, budget, g_ids, g_lps in zip(active, active_budgets, gen_ids_list, gen_lps_list):
                # Enforce per-rollout remaining token budget strictly
                if len(g_ids) > budget:
                    g_ids = g_ids[:budget]
                    g_lps = g_lps[:budget]

                if not g_ids:
                    done[i] = True
                    continue

                completion_ids[i].extend(g_ids)
                logprobs[i].extend(g_lps)
                env_mask[i].extend([1] * len(g_ids))
                turns_used[i] += 1

                turn_text = tokenizer.decode(g_ids, skip_special_tokens=False)
                if record_transcripts:
                    transcripts[i].append({"role": "assistant", "turn": turn, "content": turn_text})

                ended_with_eos = g_ids[-1] == eos_id
                commands, had_malformed = parse_bash_tool_calls(turn_text)

                if commands:
                    # Track 1 executed bash invocation per turn so `tool_successes / tool_calls`
                    # is always an exact ratio in [0.0, 1.0] even when a turn emits multiple blocks.
                    tool_calls_count[i] += 1
                    joined_cmd = "\n".join(commands)
                    bash_batch_indices.append(i)
                    bash_batch_items.append((bucket_prefixes[i], rollout_dirs[i], joined_cmd))
                    bash_ended_with_eos[i] = ended_with_eos
                    touched_sandbox[i] = True
                elif had_malformed:
                    tool_error_count[i] += 1
                    malformed_feedback_indices.append((i, ended_with_eos))
                else:
                    # No tool call -> final response -> episode finished
                    done[i] = True

            # Give immediate feedback on malformed `<tool_call>` JSON if turns remain
            for i, ended_with_eos in malformed_feedback_indices:
                if turn >= max_turns - 1:
                    done[i] = True
                    continue
                err_obs = (
                    'Tool call error: invalid JSON or unknown tool name. '
                    'Call bash using: <tool_call>\n{"name": "bash", "arguments": {"command": "..."}}\n</tool_call>'
                )
                if record_transcripts:
                    transcripts[i].append({"role": "tool", "turn": turn, "exit_code": -1, "content": err_obs})
                obs_str = format_qwen_tool_response_turn(err_obs, ended_with_eos=ended_with_eos)
                obs_ids = tokenizer.encode(obs_str, add_special_tokens=False)
                if len(completion_ids[i]) + len(obs_ids) + 16 > max_completion_length:
                    done[i] = True
                else:
                    completion_ids[i].extend(obs_ids)
                    logprobs[i].extend([0.0] * len(obs_ids))
                    env_mask[i].extend([0] * len(obs_ids))

            # Execute all valid bash tool calls concurrently across DaytonaSandboxPool
            if bash_batch_items:
                exec_results = pool.run_bash_batch(
                    bash_batch_items,
                    prefix_to_runner=prefix_to_runner,
                    max_output_chars=max_tool_output_chars,
                )

                for i, exec_res in zip(bash_batch_indices, exec_results):
                    if isinstance(exec_res, SandboxUnavailable):
                        sandbox_failed[i] = True
                        done[i] = True
                        if record_transcripts:
                            transcripts[i].append(
                                {"role": "tool", "turn": turn, "exit_code": -999, "content": f"SandboxUnavailable: {exec_res}"}
                            )
                        continue

                    out_text, exit_code = exec_res
                    if exit_code == 0:
                        tool_success_count[i] += 1
                    else:
                        tool_error_count[i] += 1

                    obs = format_tool_observation(out_text, exit_code)
                    if record_transcripts:
                        transcripts[i].append(
                            {"role": "tool", "turn": turn, "exit_code": exit_code, "content": obs}
                        )

                    # On the final allowed turn, we still executed the bash command (so
                    # `answer.txt` gets written!), but we do NOT append a dangling tool
                    # response so `completion_ids[i][-1]` remains `<|im_end|>`.
                    if turn >= max_turns - 1:
                        done[i] = True
                        continue

                    obs_str = format_qwen_tool_response_turn(
                        obs, ended_with_eos=bash_ended_with_eos[i]
                    )
                    obs_ids = tokenizer.encode(obs_str, add_special_tokens=False)
                    if len(completion_ids[i]) + len(obs_ids) + 16 > max_completion_length:
                        done[i] = True
                    else:
                        completion_ids[i].extend(obs_ids)
                        logprobs[i].extend([0.0] * len(obs_ids))
                        env_mask[i].extend([0] * len(obs_ids))

        # 3. Read `/workdir/answer.txt` (i.e. `{rollout_dir}/answer.txt`) and clean up
        mt_predictions: list[str] = [""] * n
        mt_submitted_files: list[bool] = [False] * n

        read_indices = [i for i in range(n) if touched_sandbox[i] and not sandbox_failed[i]]
        if read_indices:
            read_items = [(bucket_prefixes[i], rollout_dirs[i]) for i in read_indices]
            answers = pool.read_answers_batch(
                read_items,
                prefix_to_runner=prefix_to_runner,
                cleanup=True,
            )
            for i, ans in zip(read_indices, answers):
                if isinstance(ans, SandboxUnavailable):
                    sandbox_failed[i] = True
                elif ans is not None and ans != "":
                    mt_predictions[i] = ans
                    mt_submitted_files[i] = True
            # Mark cleaned up so the finally block doesn't double-clean
            for i in read_indices:
                touched_sandbox[i] = False

    finally:
        # Best-effort cleanup of any rollout workdirs if an exception interrupted the loop
        straggler_items = [
            (bucket_prefixes[i], rollout_dirs[i])
            for i in range(n)
            if touched_sandbox[i] and not sandbox_failed[i]
        ]
        if straggler_items:
            try:
                pool.read_answers_batch(
                    straggler_items,
                    prefix_to_runner=prefix_to_runner,
                    cleanup=True,
                )
            except Exception:
                pass

    # 4. Guard invariant for TRL: non-empty completions and exact aligned lengths
    for i in range(n):
        if not completion_ids[i]:
            completion_ids[i] = [eos_id]
            logprobs[i] = [0.0]
            env_mask[i] = [0]
        assert len(completion_ids[i]) == len(logprobs[i]) == len(env_mask[i]), (
            f"Rollout {i} length mismatch: ids={len(completion_ids[i])}, "
            f"logprobs={len(logprobs[i])}, env_mask={len(env_mask[i])}"
        )

    result: dict[str, Any] = {
        "prompt_ids": prompt_ids,
        "completion_ids": completion_ids,
        "logprobs": logprobs,
        "env_mask": env_mask,
        "mt_prediction": mt_predictions,
        "mt_submitted_file": mt_submitted_files,
        "mt_tool_calls": tool_calls_count,
        "mt_tool_successes": tool_success_count,
        "mt_tool_errors": tool_error_count,
        "mt_turns": turns_used,
        "mt_sandbox_failed": sandbox_failed,
    }
    if record_transcripts:
        result["mt_transcripts"] = transcripts

    return result

"""
Smoldataenv/eval/eval_mt_pass1.py

Greedy multi-turn pass@1 evaluation on `FineEnvs/SmolDataEnvs` (`eval_matched`,
`eval`, `test`, `eval_verified`, `test_verified`) using:
  - `env/mt_prompts.py` (exact `SmolDataEnvs-sft` prompt & `bash` tool schema)
  - `env/mt_rollout.py` (batched lockstep multi-turn vLLM + Daytona loop)
  - `train/mt_rewards.py` (official `grader.py` + anti-reward-hacking guards)

Wave-based sandbox execution:
  Processes tasks in waves of `num_sandboxes` (e.g. 4 tasks per wave on 4 Daytona
  containers) so each active task keeps its own dedicated `/home/user/input` for
  all turns of the episode — zero re-staging churn and zero cross-task clobbering.

Usage:
    # Dry run (no GPU — checks multi-turn eval plumbing on 2 tasks):
    python eval/eval_mt_pass1.py --dry-run

    # Real GPU multi-turn eval on eval_matched (88 verified tasks):
    python eval/eval_mt_pass1.py --model /vol/smoldata_outputs/sft_lily_1.5b --split eval_matched
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG
from env.data_loader import load_smoldata_split
from env.daytona_runner import DaytonaSandboxPool
from env.mt_prompts import build_mt_prompt
from env.mt_rollout import GenerateTurnFn, run_mt_episodes
from train.mt_rewards import score_mt_prediction


def _build_vllm_greedy_fn(model_id: str, max_model_len: int = 4096):
    """Initialize standalone vLLM engine + tokenizer and return `(tokenizer, generate_fn, llm)`."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.75,
        max_model_len=max_model_len,
    )

    def _generate_greedy(
        active_token_id_lists: list[list[int]],
        turn_max_tokens: int,
    ) -> tuple[list[list[int]], list[list[float | None]]]:
        sp = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=turn_max_tokens,
            repetition_penalty=1.0,
        )
        vllm_inputs = [{"prompt_token_ids": ids} for ids in active_token_id_lists]
        outputs = llm.generate(vllm_inputs, sampling_params=sp, use_tqdm=False)
        gen_ids = [list(out.outputs[0].token_ids) for out in outputs]
        gen_lps = [[0.0] * len(ids) for ids in gen_ids]
        return gen_ids, gen_lps

    return tokenizer, _generate_greedy, llm


def _build_dry_run_fn(rows: list[dict[str, Any]]):
    """Deterministic 2-turn synthetic agent (no GPU) for fast eval plumbing checks."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_CONFIG.base_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_token = tokenizer.eos_token or "<|im_end|>"
    turn_state = {"call": 0}
    answers_by_wave: list[str] = [str(r["answer"]) for r in rows]

    def _generate_dry(
        active_token_id_lists: list[list[int]],
        turn_max_tokens: int,
    ) -> tuple[list[list[int]], list[list[float | None]]]:
        step = turn_state["call"]
        turn_state["call"] += 1
        gen_ids: list[list[int]] = []
        gen_lps: list[list[float | None]] = []
        for idx in range(len(active_token_id_lists)):
            if step % 2 == 0:
                ans = answers_by_wave[idx % len(answers_by_wave)]
                cmd = f"ls /home/user/input && printf %s {json.dumps(ans)} > /workdir/answer.txt"
                payload = json.dumps({"name": "bash", "arguments": {"command": cmd}})
                text = f"<tool_call>\n{payload}\n</tool_call>{eos_token}"
            else:
                text = f"I have submitted the answer to /workdir/answer.txt.{eos_token}"
            ids = tokenizer.encode(text, add_special_tokens=False)
            gen_ids.append(ids)
            gen_lps.append([0.0] * len(ids))
        return gen_ids, gen_lps

    return tokenizer, _generate_dry


def run_mt_eval(
    model_id: str = DEFAULT_CONFIG.sft_merged_dir,
    split: str = "eval_matched",
    num_tasks: int = 0,
    max_turns: int = DEFAULT_CONFIG.mt_max_turns,
    max_tokens_per_turn: int = DEFAULT_CONFIG.mt_max_tokens_per_turn,
    max_completion_length: int = DEFAULT_CONFIG.mt_max_completion_length,
    max_tool_output_chars: int = DEFAULT_CONFIG.mt_max_tool_output_chars,
    out_path: str = "outputs/mt_eval_results.json",
    dry_run: bool = False,
    log_wandb: bool = True,
    run_tag: str = "",
) -> dict[str, Any]:
    """Run greedy multi-turn pass@1 evaluation and return the summary dict."""
    t0 = time.time()
    ds = load_smoldata_split(
        dataset_name=DEFAULT_CONFIG.dataset_name,
        split=split,
        order_mode="original",
        num_tasks=2 if dry_run else num_tasks,
        prompt_builder=lambda row: build_mt_prompt(row, input_dir=DEFAULT_CONFIG.sandbox_input_dir),
    )
    rows = list(ds)
    print(
        f"[mt-eval] model={model_id} split={split} tasks={len(rows)} "
        f"max_turns={max_turns} dry_run={dry_run}",
        flush=True,
    )

    llm_ref = None
    if dry_run:
        tokenizer, generate_fn = _build_dry_run_fn(rows)
    else:
        tokenizer, generate_fn, llm_ref = _build_vllm_greedy_fn(model_id=model_id)

    num_sbx = min(DEFAULT_CONFIG.num_sandboxes, max(1, len(rows)))
    pool = DaytonaSandboxPool(
        num_sandboxes=num_sbx,
        workers_per_sandbox=DEFAULT_CONFIG.workers_per_sandbox,
        api_key=DEFAULT_CONFIG.daytona_api_key,
        hf_token=DEFAULT_CONFIG.hf_token,
        image=DEFAULT_CONFIG.daytona_image,
        input_dir=DEFAULT_CONFIG.sandbox_input_dir,
        exec_timeout_sec=DEFAULT_CONFIG.exec_timeout_sec,
        stage_timeout_sec=DEFAULT_CONFIG.stage_timeout_sec,
    )

    records: list[dict[str, Any]] = []
    by_tier: dict[str, list[float]] = defaultdict(list)

    try:
        print(f"[mt-eval] Pre-warming {num_sbx} Daytona sandboxes...", flush=True)
        pool.warm_up()

        # Process tasks in waves of `num_sbx` so every active task has its own dedicated sandbox
        for wave_start in range(0, len(rows), num_sbx):
            wave_rows = rows[wave_start : wave_start + num_sbx]
            wave_prompts = [r["prompt"] for r in wave_rows]
            wave_prefixes = [r["bucket_prefix"] for r in wave_rows]

            ep = run_mt_episodes(
                prompts=wave_prompts,
                bucket_prefixes=wave_prefixes,
                tokenizer=tokenizer,
                pool=pool,
                generate_fn=generate_fn,
                max_turns=max_turns,
                max_tokens_per_turn=max_tokens_per_turn,
                max_completion_length=max_completion_length,
                max_tool_output_chars=max_tool_output_chars,
                record_transcripts=True,
            )

            for i, row in enumerate(wave_rows):
                pred = ep["mt_prediction"][i]
                submitted = ep["mt_submitted_file"][i]
                failed = ep["mt_sandbox_failed"][i]
                calls = ep["mt_tool_calls"][i]
                succ = ep["mt_tool_successes"][i]
                turns = ep["mt_turns"][i]

                score = score_mt_prediction(row, pred, submitted, failed)
                if score is not None:
                    by_tier[row["difficulty_tier"]].append(score)

                tool_succ_rate = (succ / calls) if calls > 0 else 0.0
                records.append(
                    {
                        "task_id": row["task_id"],
                        "tier": row["difficulty_tier"],
                        "gold": row["answer"],
                        "prediction": pred,
                        "reward": score,
                        "submitted_file": submitted,
                        "tool_used": calls > 0,
                        "tool_calls": calls,
                        "tool_successes": succ,
                        "tool_success_rate": round(tool_succ_rate, 4),
                        "turns": turns,
                        "sandbox_failed": failed,
                        "transcript": ep["mt_transcripts"][i],
                    }
                )

            done_so_far = min(wave_start + num_sbx, len(rows))
            scored_so_far = [r["reward"] for r in records if r["reward"] is not None]
            cur_acc = (sum(scored_so_far) / len(scored_so_far)) if scored_so_far else 0.0
            print(
                f"  [mt-eval] {done_so_far}/{len(rows)} tasks done | running pass@1={cur_acc:.3f}",
                flush=True,
            )
    finally:
        print("[mt-eval] Tearing down Daytona sandbox pool...", flush=True)
        pool.close()
        if llm_ref is not None:
            del llm_ref

    scored = [r["reward"] for r in records if r["reward"] is not None]
    n_rec = max(1, len(records))
    pass1 = (sum(scored) / len(scored)) if scored else None
    sub_rate = sum(1 for r in records if r["submitted_file"]) / n_rec
    tool_used_rate = sum(1 for r in records if r["tool_used"]) / n_rec
    tool_succ_rate = sum(r["tool_success_rate"] for r in records) / n_rec
    avg_turns = sum(r["turns"] for r in records) / n_rec
    avg_calls = sum(r["tool_calls"] for r in records) / n_rec

    summary: dict[str, Any] = {
        "mode": "multi-turn",
        "model": model_id,
        "split": split,
        "max_turns": max_turns,
        "n_scored": len(scored),
        "n_ungraded": len(records) - len(scored),
        "pass@1": round(pass1, 4) if pass1 is not None else None,
        "submitted_file_rate": round(sub_rate, 4),
        "tool_used_rate": round(tool_used_rate, 4),
        "tool_success_rate": round(tool_succ_rate, 4),
        "avg_turns": round(avg_turns, 2),
        "avg_tool_calls": round(avg_calls, 2),
        "by_tier": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_tier.items())},
        "elapsed_sec": round(time.time() - t0, 1),
    }

    print("\n" + json.dumps(summary, indent=2), flush=True)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"[mt-eval] wrote {out_file}", flush=True)

    if log_wandb and not dry_run and (DEFAULT_CONFIG.wandb_api_key or os.environ.get("WANDB_API_KEY")):
        import wandb

        name = run_tag or f"mt-eval-{Path(model_id).name}-{split}"
        wandb.init(project=DEFAULT_CONFIG.wandb_project, name=name, config=summary)
        metrics = {
            "mt_eval/pass@1": pass1 or 0.0,
            "mt_eval/submitted_file_rate": sub_rate,
            "mt_eval/tool_used_rate": tool_used_rate,
            "mt_eval/tool_success_rate": tool_succ_rate,
            "mt_eval/avg_turns": avg_turns,
            "mt_eval/avg_tool_calls": avg_calls,
            **{f"mt_eval/pass@1_{tier}": score for tier, score in summary["by_tier"].items()},
        }
        wandb.log(metrics)
        wandb.finish()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn greedy pass@1 eval on SmolDataEnvs.")
    parser.add_argument("--model", default=DEFAULT_CONFIG.sft_merged_dir)
    parser.add_argument(
        "--split",
        default="eval_matched",
        choices=["eval", "test", "eval_verified", "test_verified", "eval_matched"],
    )
    parser.add_argument("--num-tasks", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_CONFIG.mt_max_turns)
    parser.add_argument("--out", default="outputs/mt_eval_results.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()

    run_mt_eval(
        model_id=args.model,
        split=args.split,
        num_tasks=args.num_tasks,
        max_turns=args.max_turns,
        out_path=args.out,
        dry_run=args.dry_run,
        log_wandb=not args.no_wandb,
        run_tag=args.run_tag,
    )


if __name__ == "__main__":
    main()

"""
Smoldataenv/eval/eval_pass1.py

Greedy pass@1 evaluation on SmolDataEnvs held-out splits (`eval` = 144 tasks,
`test` = 250 tasks) using your exact `prompts.py`, `DaytonaSandboxPool`, and
official `grader.py`.

Run once BEFORE GRPO on `abhinav0231/Lily-1.5b-v0.3` and once AFTER GRPO on
your merged `abhinav0231/Lily-1.5B-Code` to measure true improvement!

Usage:
    # Dry run (no GPU — checks eval plumbing on 2 tasks with synthetic gold code)
    python eval/eval_pass1.py --dry-run

    # Real GPU eval (uses vLLM for fast greedy generation on A100 80GB)
    python eval/eval_pass1.py --model abhinav0231/Lily-1.5b-v0.3 --split eval
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG
from env.data_loader import load_smoldata_split
from env.daytona_runner import DaytonaSandboxPool
from env.prompts import build_prompt
from env.rollout import rollout_batch


def _render_prompts(tokenizer, rows: list[dict]) -> list[str]:
    """Apply the model's chat template cleanly (works on Qwen2.5 / Lily-1.5b)."""
    rendered = []
    for row in rows:
        messages = row["prompt"]
        # Some newer Qwen3 tokenizers accept `enable_thinking=False`; Qwen2.5 ignores
        # or rejects unknown kwargs, so we fall back gracefully.
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        rendered.append(text)
    return rendered


def generate_greedy(
    model_id: str,
    rows: list[dict],
    max_new_tokens: int = 1024,
    use_vllm: bool = True,
    batch_size: int = 16,
) -> list[str]:
    """
    Generate ONE greedy (temperature=0) completion per task -> exact pass@1.
    Uses vLLM by default on A100 80GB (generates 144 tasks in seconds!).
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts_text = _render_prompts(tokenizer, rows)

    if use_vllm:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            gpu_memory_utilization=0.75,
            max_model_len=4096,
        )
        # temperature=0.0 -> deterministic greedy decoding for reproducible pass@1
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
            repetition_penalty=DEFAULT_CONFIG.repetition_penalty,
        )
        outputs = llm.generate(prompts_text, sampling)
        return [o.outputs[0].text for o in outputs]

    # Fallback: plain Hugging Face transformers generation
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    completions: list[str] = []
    for i in range(0, len(prompts_text), batch_size):
        chunk = prompts_text[i : i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True).to(model.device)
        with torch.no_grad():
            ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(
            ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )
        completions.extend(decoded)
        print(f"  generated {min(i + batch_size, len(prompts_text))}/{len(prompts_text)}", flush=True)
    return completions


def run_eval(
    model_id: str = DEFAULT_CONFIG.base_model,
    split: str = "eval",
    num_tasks: int = 0,
    max_new_tokens: int = DEFAULT_CONFIG.max_completion_length,
    out_path: str = "outputs/eval_results.json",
    dry_run: bool = False,
    use_vllm: bool = True,
    log_wandb: bool = True,
    run_tag: str = "",
) -> dict:
    """Run pass@1 evaluation end-to-end and return the summary dict."""
    t0 = time.time()
    ds = load_smoldata_split(
        dataset_name=DEFAULT_CONFIG.dataset_name,
        split=split,
        order_mode="original",
        num_tasks=2 if dry_run else num_tasks,
        prompt_builder=build_prompt,
    )
    rows = list(ds)
    print(f"[eval] model={model_id} split={split} tasks={len(rows)} dry_run={dry_run}")

    # 1. Generate completions
    if dry_run:
        completions = [f"```python\nprint({r['answer']!r})\n```" for r in rows]
    else:
        completions = generate_greedy(
            model_id=model_id,
            rows=rows,
            max_new_tokens=max_new_tokens,
            use_vllm=use_vllm,
        )

    # 2. Execute & grade concurrently in DaytonaSandboxPool
    pool = DaytonaSandboxPool(
        num_sandboxes=min(DEFAULT_CONFIG.num_sandboxes, max(1, len(rows))),
        workers_per_sandbox=DEFAULT_CONFIG.workers_per_sandbox,
        api_key=DEFAULT_CONFIG.daytona_api_key,
        hf_token=DEFAULT_CONFIG.hf_token,
        image=DEFAULT_CONFIG.daytona_image,
        input_dir=DEFAULT_CONFIG.sandbox_input_dir,
        exec_timeout_sec=DEFAULT_CONFIG.exec_timeout_sec,
        stage_timeout_sec=DEFAULT_CONFIG.stage_timeout_sec,
    )
    try:
        results = rollout_batch(pool, rows, completions)
    finally:
        pool.close()

    # 3. Aggregate metrics overall and per difficulty tier
    by_tier: dict[str, list[float]] = defaultdict(list)
    records = []
    for row, comp, res in zip(rows, completions, results):
        if res["reward"] is not None:
            by_tier[row["difficulty_tier"]].append(res["reward"])
        records.append(
            {
                "task_id": row["task_id"],
                "tier": row["difficulty_tier"],
                "gold": row["answer"],
                "prediction": res["prediction"],
                "reward": res["reward"],
                "format": res["format"],
                "ran": res["ran"],
                "stderr": res["stderr"],
                "completion": comp,
            }
        )

    scored = [r["reward"] for r in records if r["reward"] is not None]
    pass1 = (sum(scored) / len(scored)) if scored else None
    fmt_rate = sum(r["format"] for r in records) / max(1, len(records))
    ran_rate = sum(r["ran"] for r in records) / max(1, len(records))

    summary = {
        "model": model_id,
        "split": split,
        "n_scored": len(scored),
        "n_ungraded": len(records) - len(scored),
        "pass@1": round(pass1, 4) if pass1 is not None else None,
        "format_rate": round(fmt_rate, 4),
        "ran_rate": round(ran_rate, 4),
        "by_tier": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_tier.items())},
        "elapsed_sec": round(time.time() - t0, 1),
    }

    print("\n" + json.dumps(summary, indent=2))
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out_file}")

    # 4. Log summary to Weights & Biases if configured
    if log_wandb and not dry_run and (DEFAULT_CONFIG.wandb_api_key or os.environ.get("WANDB_API_KEY")):
        import wandb

        name = run_tag or f"eval-{model_id.split('/')[-1]}-{split}"
        wandb.init(project=DEFAULT_CONFIG.wandb_project, name=name, config=summary)
        metrics = {
            "eval/pass@1": pass1 or 0.0,
            "eval/format_rate": fmt_rate,
            "eval/ran_rate": ran_rate,
            **{f"eval/pass@1_{tier}": score for tier, score in summary["by_tier"].items()},
        }
        wandb.log(metrics)
        wandb.finish()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pass@1 on SmolDataEnvs.")
    parser.add_argument("--model", default=DEFAULT_CONFIG.base_model)
    parser.add_argument(
        "--split",
        default="eval",
        choices=["eval", "test", "eval_verified", "test_verified", "eval_matched"],
    )
    parser.add_argument("--num-tasks", type=int, default=0)
    parser.add_argument("--out", default="outputs/eval_results.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-vllm", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()

    run_eval(
        model_id=args.model,
        split=args.split,
        num_tasks=args.num_tasks,
        out_path=args.out,
        dry_run=args.dry_run,
        use_vllm=not args.no_vllm,
        log_wandb=not args.no_wandb,
        run_tag=args.run_tag,
    )


if __name__ == "__main__":
    main()

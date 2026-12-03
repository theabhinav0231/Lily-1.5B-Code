"""
Smoldataenv/tests/test_smoke.py

Two-tier verification suite (NO GPU required):
  1. Offline unit tests (instant, zero API calls):
       python tests/test_smoke.py
     Tests prompt building, code extraction, <think> stripping, anti-hacking
     guards, local compile() fast-fail, and curriculum dataset ordering.

  2. Live Daytona end-to-end smoke test (real Daytona sandboxes + real CSV staging):
       python tests/test_smoke.py --live
     Spins up a 2-sandbox DaytonaSandboxPool, stages real SmolDataEnvs CSVs from
     the HF bucket, runs gold/wrong/crashing/syntax-error completions concurrently,
     and verifies rewards == [1.0, 0.0, 0.0, 0.0, 1.0] before tearing down.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Make sure `Smoldataenv` root is on sys.path when run from any directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG
from env.data_loader import load_smoldata_split
from env.daytona_runner import DaytonaSandboxPool
from env.prompts import build_prompt, extract_code, has_code_fence
from env.rollout import last_line, looks_like_a_command, rollout_batch, rollout_one


# ---------------------------------------------------------------------------
# 1. Offline Unit Tests (Instant, No Daytona / No GPU)
# ---------------------------------------------------------------------------

def test_prompts_and_extraction() -> None:
    """Verify prompt formatting, zero-file fallback, and code block extraction."""
    # Normal row with file list
    row = {"question": "What is the mean age?", "files": ["train.csv", "test.csv"]}
    msgs = build_prompt(row)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "- train.csv" in msgs[1]["content"]

    # Edge case: empty files list should instruct model to call os.listdir
    empty_row = {"question": "Count rows.", "files": []}
    empty_msgs = build_prompt(empty_row)
    assert "os.listdir" in empty_msgs[1]["content"]

    # Last fenced block wins, and <think> blocks are stripped cleanly
    comp = (
        "<think>Let me think...\n```python\nprint('draft')\n```\n</think>\n"
        "Here is the final code:\n```python\nprint(42)\n```"
    )
    assert has_code_fence(comp) is True
    assert extract_code(comp) == "print(42)"

    # Conversational list format (what TRL GRPOTrainer passes)
    conv_comp = [{"role": "assistant", "content": "```py\nx = 1\nprint(x)\n```"}]
    assert has_code_fence(conv_comp) is True
    assert extract_code(conv_comp) == "x = 1\nprint(x)"

    # Raw text without fences -> has_code_fence is False
    assert has_code_fence("just some prose") is False

    print("[PASS] prompts & extraction")


def test_anti_hacking_and_last_line() -> None:
    """Verify command-shaped answers are blocked while legitimate >50K passes."""
    assert last_line("\n  debug info \n  42.5 \n\n") == "42.5"
    assert last_line("   \n  ") == ""

    # Should block shell commands / redirects / pipes
    assert looks_like_a_command('echo "2.14" > answer.txt') is True
    assert looks_like_a_command("cat data.csv | wc -l") is True

    # Must NOT block legitimate dataset labels starting with '>'
    assert looks_like_a_command(">50K") is False
    assert looks_like_a_command("> 2 Years") is False
    assert looks_like_a_command("42.15") is False

    print("[PASS] anti-hacking & last_line")


def test_local_compile_fast_fail() -> None:
    """Syntax errors must score 0.0 locally without ever calling Daytona."""

    class _DummyRunner:
        def run(self, bucket_prefix: str, code: str):
            raise AssertionError("Daytona runner should NEVER be called on syntax error!")

    dummy_row = {
        "answer": "42",
        "reward_mode": "exact",
        "atol": 0.0,
        "rtol": 0.0,
        "bucket_prefix": "unused",
    }
    res = rollout_one(_DummyRunner(), dummy_row, "```python\ndef broken(:\n```")  # type: ignore[arg-type]
    assert res["reward"] == 0.0
    assert res["format"] == 1.0
    assert res["ran"] == 0.0
    assert res["stderr"].startswith("syntax:")

    print("[PASS] local compile() fast-fail")


def test_curriculum_ordering() -> None:
    """Verify curriculum loader orders tasks easy -> medium -> hard."""
    ds = load_smoldata_split(
        dataset_name=DEFAULT_CONFIG.dataset_name,
        split="eval",
        order_mode="curriculum",
        num_tasks=30,
        seed=42,
        prompt_builder=build_prompt,
    )
    tiers = list(ds["difficulty_tier"])
    rank = {"easy": 0, "medium": 1, "hard": 2}
    ranks = [rank[t.lower()] for t in tiers]
    assert ranks == sorted(ranks), f"Curriculum not sorted! Got tiers: {tiers}"
    assert "prompt" in ds.column_names
    print(f"[PASS] curriculum ordering ({len(ds)} tasks: {tiers.count('easy')} easy, "
          f"{tiers.count('medium')} medium, {tiers.count('hard')} hard)")


# ---------------------------------------------------------------------------
# 2. Live Daytona End-to-End Smoke Test (Real Sandboxes + Real CSV Staging)
# ---------------------------------------------------------------------------

def test_live_daytona_pool() -> None:
    """
    Spin up a 2-sandbox DaytonaSandboxPool, stage real SmolDataEnvs CSVs,
    and run 5 completions concurrently (gold, wrong, crash, syntax error, gold+ls).
    """
    print("\n--- Starting LIVE Daytona Smoke Test (2 sandboxes, 5 completions) ---")
    ds = load_smoldata_split(
        dataset_name=DEFAULT_CONFIG.dataset_name,
        split="eval",
        order_mode="original",
        num_tasks=2,
        prompt_builder=build_prompt,
    )
    row0, row1 = ds[0], ds[1]

    # Build a realistic mini-batch mixing 2 tasks and 5 outcome types:
    #   0: Task 0, prints gold answer (and checks /home/user/input has real files) -> 1.0
    #   1: Task 0, prints wrong answer -> 0.0 (ran=1.0)
    #   2: Task 0, runtime crash (1/0) -> 0.0 (ran=0.0)
    #   3: Task 0, syntax error (never hits Daytona!) -> 0.0 (ran=0.0)
    #   4: Task 1, prints gold answer -> 1.0
    rows = [row0, row0, row0, row0, row1]
    completions = [
        f"```python\nimport os\nfiles = os.listdir('/home/user/input')\nassert len(files) > 0, 'no CSVs staged!'\nprint({row0['answer']!r})\n```",
        "```python\nprint('definitely_wrong_answer_xyz')\n```",
        "```python\nprint(1 / 0)\n```",
        "```python\nfor x in\n```",
        f"```python\nimport os\nassert len(os.listdir('/home/user/input')) > 0\nprint({row1['answer']!r})\n```",
    ]

    pool = DaytonaSandboxPool(
        num_sandboxes=2,
        workers_per_sandbox=4,
        api_key=DEFAULT_CONFIG.daytona_api_key,
        hf_token=DEFAULT_CONFIG.hf_token,
        image=DEFAULT_CONFIG.daytona_image,
        input_dir=DEFAULT_CONFIG.sandbox_input_dir,
        exec_timeout_sec=DEFAULT_CONFIG.exec_timeout_sec,
        stage_timeout_sec=DEFAULT_CONFIG.stage_timeout_sec,
    )

    t0 = time.time()
    try:
        print("Warming up 2 Daytona sandboxes in parallel...")
        pool.warm_up()
        t_warm = time.time() - t0
        print(f"Pool warmed in {t_warm:.1f}s. Running 5 completions concurrently...")

        t_run = time.time()
        results = rollout_batch(pool, rows, completions)
        dt_run = time.time() - t_run
        print(f"Batch finished in {dt_run:.1f}s:\n")

        for i, (r, res) in enumerate(zip(rows, results)):
            print(
                f"  [{i}] task={r['task_id'][:22]:22} "
                f"reward={res['reward']} fmt={res['format']} ran={res['ran']} "
                f"got={res['prediction'][:20]!r} err={res['stderr'][:60]!r}"
            )

        assert results[0]["reward"] == 1.0 and results[0]["ran"] == 1.0, f"Expected gold=1.0, got {results[0]}"
        assert results[1]["reward"] == 0.0 and results[1]["ran"] == 1.0, f"Expected wrong=0.0, got {results[1]}"
        assert results[2]["reward"] == 0.0 and results[2]["ran"] == 0.0, f"Expected crash=0.0, got {results[2]}"
        assert results[3]["reward"] == 0.0 and results[3]["ran"] == 0.0, f"Expected syntax=0.0, got {results[3]}"
        assert results[4]["reward"] == 1.0 and results[4]["ran"] == 1.0, f"Expected task1 gold=1.0, got {results[4]}"
        print("\n[PASS] LIVE Daytona smoke test passed! All rewards & CSV staging verified.")
    finally:
        print("Tearing down Daytona sandboxes...")
        pool.close()


if __name__ == "__main__":
    test_prompts_and_extraction()
    test_anti_hacking_and_last_line()
    test_local_compile_fast_fail()
    test_curriculum_ordering()

    if "--live" in sys.argv:
        test_live_daytona_pool()
    else:
        print("\nOffline checks passed! Run with `--live` to test real Daytona sandboxes:")
        print("  python Smoldataenv/tests/test_smoke.py --live")

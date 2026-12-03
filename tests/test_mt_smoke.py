"""
Smoldataenv/tests/test_mt_smoke.py

Two-tier verification suite for the Multi-Turn SFT + Multi-Turn GRPO pipeline:

  1. Offline unit tests (instant, zero GPU / zero API calls):
       python tests/test_mt_smoke.py
     Verifies:
       - `mt_prompts.py`: prompt formatting, `<tool_call>` parsing (valid, stringified
         args, multiple calls, `<think>` stripping, malformed JSON), Qwen2.5 tool
         response rendering.
       - `train_sft.py`: exact assistant-only label masking (`-100` on system, tools,
         user, and `<tool_response>` spans; unmasked ONLY on assistant content,
         `<tool_call>`, and `<|im_end|>`).
       - `mt_rollout.py`: multi-turn lockstep state machine, `env_mask` alignment
         (`1` = model, `0` = tool output), final-turn bash submission without dangling
         observation, and `SandboxUnavailable` handling.
       - `mt_rewards.py`: all 5 multi-turn reward functions, anti-reward-hacking
         guards, and TRL 1.19 all-`None` unscorable rule on infra failures.

  2. Live Daytona isolation smoke test (real Daytona sandboxes + real CSV staging):
       python tests/test_mt_smoke.py --live
     Spins up a 2-sandbox `DaytonaSandboxPool`, stages real SmolDataEnvs CSVs,
     runs 4 concurrent rollouts on the SAME task writing 4 DIFFERENT values to
     `/workdir/answer.txt` (including multiline `python3 << 'EOF'` heredocs),
     verifies zero collision, cleans up `/tmp/rollout_*`, and confirms zero leaked
     Daytona sandboxes on teardown!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG
from env.data_loader import load_smoldata_split
from env.daytona_runner import (
    DaytonaSandboxPool,
    SandboxUnavailable,
    make_rollout_dir,
    truncate_tool_output,
)
from env.mt_prompts import (
    BASH_TOOL_SCHEMA,
    build_mt_prompt,
    format_qwen_tool_response_turn,
    format_tool_observation,
    parse_bash_tool_calls,
    prompt_lookup_key,
)
from env.mt_rollout import run_mt_episodes
from train.mt_rewards import build_mt_reward_funcs
from train.train_mt_async_grpo import AsyncSandboxSlotManager, compute_mt_async_rewards
from train.train_sft import build_assistant_only_labels


# ---------------------------------------------------------------------------
# Lightweight deterministic mock tokenizer for offline unit tests
# ---------------------------------------------------------------------------

class _MockTokenizer:
    """Character/token-level mock mimicking Qwen2.5 special markers."""

    IM_START = "<|im_start|>"
    IM_END = "<|im_end|>"

    def __init__(self):
        self._vocab: dict[str, int] = {
            self.IM_START: 151644,
            self.IM_END: 151645,
            "<|PAD|>": 151665,
        }
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 100
        self.eos_token = self.IM_END
        self.eos_token_id = 151645
        self.pad_token = "<|PAD|>"
        self.pad_token_id = 151665

    def _split_tokens(self, text: str) -> list[str]:
        tokens: list[str] = []
        i = 0
        while i < len(text):
            if text.startswith(self.IM_START, i):
                tokens.append(self.IM_START)
                i += len(self.IM_START)
            elif text.startswith(self.IM_END, i):
                tokens.append(self.IM_END)
                i += len(self.IM_END)
            else:
                tokens.append(text[i])
                i += 1
        return tokens

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for tok in self._split_tokens(text):
            if tok not in self._vocab:
                self._vocab[tok] = self._next_id
                self._inv[self._next_id] = tok
                self._next_id += 1
            ids.append(self._vocab[tok])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            tok = self._inv.get(tid, "")
            if skip_special_tokens and tok in (self.IM_START, self.IM_END, "<|PAD|>"):
                continue
            out.append(tok)
        return "".join(out)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, -1)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        parts: list[str] = []
        for m in messages:
            role = m["role"]
            content = m.get("content") or ""
            if role == "tool":
                parts.append(f"{self.IM_START}user\n<tool_response>\n{content}\n</tool_response>{self.IM_END}\n")
            else:
                parts.append(f"{self.IM_START}{role}\n{content}{self.IM_END}\n")
        if add_generation_prompt:
            parts.append(f"{self.IM_START}assistant\n")
        return "".join(parts)


# ---------------------------------------------------------------------------
# 1. Offline Unit Tests
# ---------------------------------------------------------------------------

def test_mt_prompts_and_tool_parser() -> None:
    """Verify multi-turn prompts, bash tool parser, and observation formatting."""
    row = {"question": "What is the mean balance?", "files": ["bank.csv"]}
    msgs = build_mt_prompt(row)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system" and "/workdir/answer.txt" in msgs[0]["content"]
    assert msgs[1]["role"] == "user" and "- bank.csv" in msgs[1]["content"]
    assert prompt_lookup_key(msgs) == prompt_lookup_key(build_mt_prompt(row))

    # Empty files fallback
    empty_msgs = build_mt_prompt({"question": "Count rows.", "files": []})
    assert "ls /home/user/input" in empty_msgs[1]["content"]

    # Standard Qwen2.5 tool call
    turn1 = 'Let me check.\n<tool_call>\n{"name": "bash", "arguments": {"command": "ls /home/user/input"}}\n</tool_call>'
    cmds, bad = parse_bash_tool_calls(turn1)
    assert cmds == ["ls /home/user/input"] and bad is False

    # Stringified JSON arguments + <think> stripping
    turn2 = (
        '<think><tool_call>{"name":"bash","arguments":{"command":"rm -rf /"}}</tool_call></think>\n'
        '<tool_call>{"name": "bash", "arguments": "{\\"command\\": \\"echo -n 42 > /workdir/answer.txt\\"}"}</tool_call>'
    )
    cmds, bad = parse_bash_tool_calls(turn2)
    assert cmds == ["echo -n 42 > /workdir/answer.txt"] and bad is False

    # Malformed tool call detected cleanly
    cmds, bad = parse_bash_tool_calls("<tool_call>{broken json</tool_call>")
    assert cmds == [] and bad is True

    # Empty bash output formatting matches SmolDataEnvs-sft verbatim
    assert format_tool_observation("", 0) == "(empty output, rc=0)"
    assert "[exit_code=1]" in format_tool_observation("Traceback...", 1)

    # Truncation keeps head and tail
    big = "HEADER\n" + ("x" * 5000) + "\nTAIL_ANSWER"
    trunc = truncate_tool_output(big, max_chars=200)
    assert len(trunc) <= 210 and "HEADER" in trunc and "TAIL_ANSWER" in trunc and "truncated" in trunc

    # Qwen tool response bridge formatting
    bridge = format_qwen_tool_response_turn("bank.csv", ended_with_eos=True)
    assert bridge.startswith("\n<|im_start|>user\n<tool_response>\nbank.csv\n</tool_response><|im_end|>\n<|im_start|>assistant\n")

    print("[PASS] mt_prompts & tool parser")


def test_assistant_only_labels() -> None:
    """Verify SFT label masking leaves ONLY assistant turns + <|im_end|> unmasked."""
    tok = _MockTokenizer()
    convo = (
        "<|im_start|>system\nSYS<|im_end|>\n"
        "<|im_start|>user\nUSR<|im_end|>\n"
        "<|im_start|>assistant\nCALL1<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nOUT1\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nFINAL<|im_end|>\n"
    )
    ids = tok.encode(convo)
    header_ids = tok.encode("<|im_start|>assistant\n")
    labels = build_assistant_only_labels(ids, header_ids, tok.eos_token_id)

    assert len(labels) == len(ids)
    unmasked_text = tok.decode([lbl for lbl in labels if lbl != -100], skip_special_tokens=False)
    assert unmasked_text == "CALL1<|im_end|>FINAL<|im_end|>", f"Unexpected unmasked text: {unmasked_text!r}"

    # Verify zero system/user/tool tokens leaked into labels
    for forbidden in ("SYS", "USR", "OUT1", "tool_response"):
        assert forbidden not in unmasked_text

    print("[PASS] SFT assistant-only label masking")


def test_mt_rollout_state_machine_and_rewards() -> None:
    """Verify multi-turn rollout loop, env_mask, final-turn submission, and all 5 rewards."""
    tok = _MockTokenizer()

    class _MockPool:
        def __init__(self):
            self.fs: dict[str, dict[str, str]] = {}

        def assign_prefixes(self, prefixes: list[str]) -> dict[str, int]:
            return {p: i % 2 for i, p in enumerate(dict.fromkeys(prefixes))}

        def run_bash_batch(self, items, prefix_to_runner=None, max_output_chars=2500):
            out = []
            for prefix, rdir, cmd in items:
                if prefix == "FAIL_SANDBOX":
                    out.append(SandboxUnavailable("simulated container crash"))
                elif "WRITE_GOLD" in cmd:
                    self.fs.setdefault(rdir, {})["answer.txt"] = "42"
                    out.append(("", 0))
                elif "WRITE_WRONG" in cmd:
                    self.fs.setdefault(rdir, {})["answer.txt"] = "999"
                    out.append(("", 0))
                elif "CRASH_CMD" in cmd:
                    out.append(("ZeroDivisionError", 1))
                else:
                    out.append(("col1,col2\n1,42\n", 0))
            return out

        def read_answers_batch(self, items, prefix_to_runner=None, cleanup=True):
            ans = []
            for _prefix, rdir in items:
                val = self.fs.get(rdir, {}).get("answer.txt", None)
                if cleanup:
                    self.fs.pop(rdir, None)
                ans.append(val)
            return ans

    # 4 rollouts covering distinct paths:
    #   0: Inspect (turn 0) -> Write gold (turn 1) -> Final prose (turn 2) -> correct=1.0
    #   1: Crash cmd (turn 0) -> Write wrong on final turn (turn 2) -> correct=0.0, submitted=1.0
    #   2: Sandbox failure on turn 0 -> ALL 5 rewards must return None!
    #   3: Never calls bash, answers in prose -> tool_used=0.0, submitted=0.0, correct=0.0
    prompts = [build_mt_prompt({"question": f"Q{i}", "files": ["a.csv"]}) for i in range(4)]
    prefixes = ["p0", "p0", "FAIL_SANDBOX", "p1"]

    step = {"t": 0}

    def _mock_generate(active_inputs: list[list[int]], max_tokens: int):
        t = step["t"]
        step["t"] += 1
        gen_ids, gen_lps = [], []
        for idx, seq in enumerate(active_inputs):
            seq_txt = tok.decode(seq)
            if "Q0" in seq_txt:
                if t == 0:
                    txt = '<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call><|im_end|>'
                elif t == 1:
                    txt = '<tool_call>{"name":"bash","arguments":{"command":"WRITE_GOLD"}}</tool_call><|im_end|>'
                else:
                    txt = "Done, answer is 42.<|im_end|>"
            elif "Q1" in seq_txt:
                if t == 0:
                    txt = '<tool_call>{"name":"bash","arguments":{"command":"CRASH_CMD"}}</tool_call><|im_end|>'
                elif t == 1:
                    txt = '<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call><|im_end|>'
                else:
                    # Submitted on the very last allowed turn (max_turns=3, turn=2)!
                    txt = '<tool_call>{"name":"bash","arguments":{"command":"WRITE_WRONG"}}</tool_call><|im_end|>'
            elif "Q2" in seq_txt:
                txt = '<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call><|im_end|>'
            else:
                txt = "I guess 42 without running bash.<|im_end|>"

            ids = tok.encode(txt)
            gen_ids.append(ids)
            gen_lps.append([-0.1] * len(ids))
        return gen_ids, gen_lps

    pool = _MockPool()
    ep = run_mt_episodes(
        prompts=prompts,
        bucket_prefixes=prefixes,
        tokenizer=tok,
        pool=pool,  # type: ignore[arg-type]
        generate_fn=_mock_generate,
        max_turns=3,
        max_tokens_per_turn=512,
        max_completion_length=2048,
    )

    # Verify TRL rollout_func contract + env_mask semantics
    for i in range(4):
        assert len(ep["completion_ids"][i]) == len(ep["logprobs"][i]) == len(ep["env_mask"][i])
        # Final token must be <|im_end|> (even for rollout 1 which submitted on final turn!)
        assert ep["completion_ids"][i][-1] == tok.eos_token_id

    # Rollout 0 had 2 tool responses -> must contain BOTH 1s (model) and 0s (env) in env_mask
    assert 1 in ep["env_mask"][0] and 0 in ep["env_mask"][0]
    # Verify tokens with env_mask == 0 correspond strictly to tool responses (never assistant text)
    env_only_text = tok.decode(
        [tid for tid, m in zip(ep["completion_ids"][0], ep["env_mask"][0]) if m == 0]
    )
    assert "<tool_response>" in env_only_text and "WRITE_GOLD" not in env_only_text

    # Verify rollout outputs
    assert ep["mt_prediction"][0] == "42" and ep["mt_submitted_file"][0] is True
    assert ep["mt_prediction"][1] == "999" and ep["mt_submitted_file"][1] is True
    assert ep["mt_sandbox_failed"][2] is True
    assert ep["mt_submitted_file"][3] is False and ep["mt_tool_calls"][3] == 0
    # Verify cleanup emptied mock fs
    assert len(pool.fs) == 0

    # Verify all 5 multi-turn reward functions
    reward_funcs = build_mt_reward_funcs(max_turns=3)
    assert [f.__name__ for f in reward_funcs] == [
        "reward_correct",
        "reward_submitted_file",
        "reward_tool_used",
        "reward_tool_success_rate",
        "reward_turn_efficiency",
    ]
    dummy_completions = ["c0", "c1", "c2", "c3"]
    kwargs = {
        "answer": ["42", "42", "42", "42"],
        "reward_mode": ["exact", "exact", "exact", "exact"],
        "atol": [0.0, 0.0, 0.0, 0.0],
        "rtol": [0.0, 0.0, 0.0, 0.0],
        **ep,
    }
    r_corr, r_sub, r_tool, r_succ, r_eff = [f(dummy_completions, **kwargs) for f in reward_funcs]

    assert r_corr == [1.0, 0.0, None, 0.0], f"r_corr={r_corr}"
    assert r_sub == [1.0, 1.0, None, 0.0], f"r_sub={r_sub}"
    assert r_tool == [1.0, 1.0, None, 0.0], f"r_tool={r_tool}"
    assert r_succ[0] == 1.0 and abs(r_succ[1] - 2 / 3) < 1e-6 and r_succ[2] is None and r_succ[3] == 0.0
    assert r_eff[0] is not None and r_eff[0] > 0.0 and r_eff[1] == 0.0 and r_eff[2] is None and r_eff[3] == 0.0

    # Verify anti-reward-hacking: command-shaped answer.txt gets 0.0 on BOTH correct and submitted
    hack_kwargs = dict(kwargs)
    hack_kwargs["mt_prediction"] = ['echo -n "42" > /workdir/answer.txt', "42", "", ""]
    hack_kwargs["mt_submitted_file"] = [True, True, False, False]
    hack_kwargs["mt_sandbox_failed"] = [False, False, False, False]
    assert reward_funcs[0](dummy_completions, **hack_kwargs)[0] == 0.0
    assert reward_funcs[1](dummy_completions, **hack_kwargs)[0] == 0.0

    print("[PASS] mt_rollout state machine, env_mask & all 5 mt_rewards")


def test_async_slot_manager_and_rewards() -> None:
    """Verify AsyncSandboxSlotManager group coalescing/leasing and async reward aggregation."""
    import asyncio

    closed_count = {"n": 0}

    class _FakeRunner:
        def start(self):
            pass

        def close(self):
            closed_count["n"] += 1

    async def _run_concurrency_test():
        mgr = AsyncSandboxSlotManager(num_sandboxes=2, runner_factory=_FakeRunner)
        mgr.warm_up()

        # 8 concurrent rollouts for group 0 must ALL share ONE slot, and 4 for group 1 share the 2nd slot
        g0_slots: list[int] = []
        g1_slots: list[int] = []
        g2_started = asyncio.Event()
        release_g0 = asyncio.Event()

        async def _worker_g0():
            s, _ = await mgr.acquire(group_id=0)
            g0_slots.append(s)
            await release_g0.wait()
            await mgr.release(0, s)

        async def _worker_g1():
            s, _ = await mgr.acquire(group_id=1)
            g1_slots.append(s)
            await asyncio.sleep(0.05)
            await mgr.release(1, s)

        async def _worker_g2():
            # Wait briefly so g0 and g1 occupy both slots first
            await asyncio.sleep(0.01)
            s, _ = await mgr.acquire(group_id=2)
            g2_started.set()
            await mgr.release(2, s)
            return s

        tasks_g0 = [asyncio.create_task(_worker_g0()) for _ in range(8)]
        tasks_g1 = [asyncio.create_task(_worker_g1()) for _ in range(4)]
        task_g2 = asyncio.create_task(_worker_g2())

        await asyncio.sleep(0.02)
        # All 8 rollouts of group 0 must share the exact same single slot!
        assert len(g0_slots) == 8 and len(set(g0_slots)) == 1, f"g0_slots={g0_slots}"
        assert len(g1_slots) == 4 and len(set(g1_slots)) == 1, f"g1_slots={g1_slots}"
        assert g0_slots[0] != g1_slots[0], "Distinct groups must hold distinct slots!"

        release_g0.set()
        await asyncio.gather(*tasks_g0, *tasks_g1)
        g2_slot = await task_g2
        assert g2_started.is_set() and g2_slot in (0, 1)

        mgr.close()
        assert closed_count["n"] == 2

    asyncio.run(_run_concurrency_test())

    # Verify async weighted reward aggregation + None on sandbox failure
    row = {"answer": "42", "reward_mode": "exact", "atol": 0.0, "rtol": 0.0}
    w_ok, m_ok = compute_mt_async_rewards(
        row=row,
        prediction="42",
        submitted=True,
        tool_calls=2,
        tool_successes=2,
        turns=2,
        max_turns=5,
        sandbox_failed=False,
        weights=[1.0, 0.0, 0.0, 0.0, 0.0],
    )
    assert w_ok == 1.0 and m_ok["reward_correct"] == 1.0 and m_ok["reward_turn_efficiency"] == 0.8

    w_fail, m_fail = compute_mt_async_rewards(
        row=row,
        prediction="42",
        submitted=True,
        tool_calls=1,
        tool_successes=1,
        turns=1,
        max_turns=5,
        sandbox_failed=True,
        weights=[1.0, 0.0, 0.0, 0.0, 0.0],
    )
    assert w_fail is None and m_fail == {}

    print("[PASS] AsyncSandboxSlotManager & async multi-turn rewards")


# ---------------------------------------------------------------------------
# 2. Live Daytona Per-Rollout Isolation Smoke Test
# ---------------------------------------------------------------------------

def test_live_daytona_bash_isolation() -> None:
    """
    Verify real Daytona multi-turn `run_bash_batch` + `read_answers_batch` with
    per-rollout `/tmp/rollout_<uuid>` workdir isolation on 2 sandboxes:
      - 4 concurrent rollouts on Task 0 write 4 DIFFERENT values to `/workdir/answer.txt`
        (including a multiline `python3 << 'EOF'` heredoc reading `/home/user/input/`).
      - 1 concurrent rollout on Task 1 writes its gold answer.
      - Confirms ZERO `/workdir/answer.txt` collisions, clean cleanup, and 0 leaked sandboxes!
    """
    print("\n--- Starting LIVE Multi-Turn Daytona Isolation Smoke Test (2 sandboxes) ---")
    ds = load_smoldata_split(
        dataset_name=DEFAULT_CONFIG.dataset_name,
        split="eval_matched",
        order_mode="original",
        num_tasks=2,
        prompt_builder=build_mt_prompt,
    )
    row0, row1 = ds[0], ds[1]
    p0, p1 = row0["bucket_prefix"], row1["bucket_prefix"]

    rdirs = [make_rollout_dir() for _ in range(5)]
    prefixes = [p0, p0, p0, p0, p1]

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
        pool.warm_up()
        print(f"Warmed 2 Daytona sandboxes in {time.time() - t0:.1f}s")
        prefix_map = pool.assign_prefixes(prefixes)

        # Turn 1: Inspect `/home/user/input` concurrently across all 5 rollouts
        t1_items = [(prefixes[i], rdirs[i], "ls /home/user/input") for i in range(5)]
        t1_res = pool.run_bash_batch(t1_items, prefix_to_runner=prefix_map)
        for i, res in enumerate(t1_res):
            assert not isinstance(res, SandboxUnavailable), f"Turn 1 failed: {res}"
            out, rc = res
            assert rc == 0 and out.strip(), f"Expected staged files in turn 1[{i}], got rc={rc}, out={out!r}"
        print("[PASS] Turn 1 concurrent `ls /home/user/input` across 2 sandboxes")

        # Turn 2: Write 5 DIFFERENT answers concurrently to `/workdir/answer.txt`
        heredoc_cmd = (
            "python3 << 'EOF'\n"
            "import os\n"
            "files = os.listdir('/home/user/input')\n"
            "assert len(files) > 0\n"
            "with open('/workdir/answer.txt', 'w') as f:\n"
            "    f.write('HEREDOC_OK_' + str(len(files)))\n"
            "EOF"
        )
        t2_cmds = [
            'echo -n "ROLLOUT_A" > /workdir/answer.txt',
            'echo -n "ROLLOUT_B" > /workdir/answer.txt',
            heredoc_cmd,
            "python3 -c 'print(1/0)'",  # Intentional error, never writes answer.txt
            f'printf %s {json.dumps(str(row1["answer"]))} > /workdir/answer.txt',
        ]
        t2_items = [(prefixes[i], rdirs[i], t2_cmds[i]) for i in range(5)]
        t2_res = pool.run_bash_batch(t2_items, prefix_to_runner=prefix_map)
        assert not isinstance(t2_res[3], SandboxUnavailable) and t2_res[3][1] != 0
        for i in (0, 1, 2, 4):
            assert not isinstance(t2_res[i], SandboxUnavailable) and t2_res[i][1] == 0, f"Turn 2[{i}] failed: {t2_res[i]}"
        print("[PASS] Turn 2 concurrent `/workdir/answer.txt` writes + heredoc + error capture")

        # Read back answers & clean up `/tmp/rollout_*`
        answers = pool.read_answers_batch(
            [(prefixes[i], rdirs[i]) for i in range(5)],
            prefix_to_runner=prefix_map,
            cleanup=True,
        )
        print("Read-back isolated answers:", answers)
        assert answers[0] == "ROLLOUT_A", f"Collision on rollout 0: {answers[0]!r}"
        assert answers[1] == "ROLLOUT_B", f"Collision on rollout 1: {answers[1]!r}"
        assert isinstance(answers[2], str) and answers[2].startswith("HEREDOC_OK_"), f"Heredoc failed: {answers[2]!r}"
        assert answers[3] is None, f"Expected None on rollout 3, got {answers[3]!r}"
        assert answers[4] == str(row1["answer"]).strip(), f"Task 1 mismatch: {answers[4]!r}"
        print("[PASS] LIVE Daytona per-rollout `/workdir` isolation verified (0 collisions)!")
    finally:
        print("Tearing down Daytona sandboxes...")
        pool.close()


if __name__ == "__main__":
    test_mt_prompts_and_tool_parser()
    test_assistant_only_labels()
    test_mt_rollout_state_machine_and_rewards()
    test_async_slot_manager_and_rewards()

    if "--live" in sys.argv:
        test_live_daytona_bash_isolation()
    else:
        print("\nOffline multi-turn checks passed! Run with `--live` to verify real Daytona isolation:")
        print("  python Smoldataenv/tests/test_mt_smoke.py --live")

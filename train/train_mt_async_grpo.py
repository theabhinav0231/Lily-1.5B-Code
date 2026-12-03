"""
Smoldataenv/train/train_mt_async_grpo.py

2-GPU Asynchronous Multi-Turn Tool-Calling GRPO using TRL 1.19 `AsyncGRPOTrainer`:
  - GPU 0 (`CUDA_VISIBLE_DEVICES=0`): Dedicated `vllm serve` server running
    continuous-batching multi-turn inference with `--enable-lora` and
    `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` + `VLLM_SERVER_DEV_MODE=1`.
  - GPU 1 (`CUDA_VISIBLE_DEVICES=1`): Dedicated `SmolDataAsyncGRPOTrainer` running
    packed tree-attention multi-turn gradient updates and syncing the ~36 MB LoRA
    adapter to GPU 0 via HTTP (`POST /v1/load_lora_adapter`) every `weight_sync_steps`.
  - Background `AsyncRolloutWorker` (CPU + asyncio): Runs `SmolDataAsyncRolloutLoop`
    with `AsyncSandboxSlotManager` leasing up to `8` Daytona sandboxes by `group_id`
    so all `G=8` rollouts of a task share one container's `/home/user/input` with
    isolated `/tmp/rollout_<uuid>` workdirs and zero cross-task clobbering.

Usage (usually launched by `infra/train_modal.py --mode mt-async-smoke | mt-async-train`):
    CUDA_VISIBLE_DEVICES=1 python train/train_mt_async_grpo.py \
        --model /vol/smoldata_outputs/sft_lily_1.5b \
        --vllm-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG, SmolDataConfig
from env.data_loader import load_smoldata_split
from env.daytona_runner import DaytonaSandboxRunner, SandboxUnavailable, make_rollout_dir
from env.mt_prompts import (
    BASH_TOOL_SCHEMA,
    build_mt_prompt,
    format_qwen_tool_response_turn,
    format_tool_observation,
    parse_bash_tool_calls,
    prompt_lookup_key,
)
from train.mt_rewards import _is_valid_submission, score_mt_prediction

# Import TRL AsyncGRPO primitives at module level so spawned AsyncRolloutWorker
# can unpickle `SmolDataAsyncGRPOConfig` and `SmolDataAsyncRolloutLoop` cleanly.
try:
    from trl import AsyncGRPOConfig, AsyncGRPOTrainer
    from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout, TurnRecord
except ImportError:  # Allows offline unit testing on machines without TRL 1.19
    AsyncGRPOConfig = object  # type: ignore[misc,assignment]
    AsyncGRPOTrainer = object  # type: ignore[misc,assignment]
    AsyncRolloutLoop = object  # type: ignore[misc,assignment]
    Rollout = None  # type: ignore[assignment]
    TurnRecord = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Group-Leased Async Daytona Sandbox Slot Manager
# ---------------------------------------------------------------------------

class AsyncSandboxSlotManager:
    """
    Manages a fixed pool of `num_sandboxes` (<= 8) `DaytonaSandboxRunner` containers
    for asynchronous multi-turn rollouts.

    Guarantees:
      - All `G=8` concurrent rollouts belonging to the SAME `group_id` share ONE
        dedicated sandbox slot (so `/home/user/input` is staged once and never
        clobbered by another task!).
      - Each rollout still writes to its own `/tmp/rollout_<uuid>` workdir.
      - When all `num_sandboxes` slots are busy with distinct groups, new groups
        await cleanly without busy-waiting or leaking containers.
      - `close()` destroys all Daytona sandboxes in parallel on shutdown.
    """

    def __init__(
        self,
        num_sandboxes: int = 8,
        runner_factory: Optional[Callable[[], Any]] = None,
        registry_path: Optional[str] = None,
        **runner_kwargs,
    ):
        self.num_sandboxes = max(1, int(num_sandboxes))
        self.registry_path = registry_path
        if runner_factory is not None:
            self._runners = [runner_factory() for _ in range(self.num_sandboxes)]
        else:
            self._runners = [DaytonaSandboxRunner(**runner_kwargs) for _ in range(self.num_sandboxes)]

        self._warmed = False
        self._lock: Optional[asyncio.Lock] = None
        self._free_slots: Optional[asyncio.Queue[int]] = None
        self._group_to_slot: dict[int, int] = {}
        self._slot_refcount: dict[int, int] = {}
        self._group_waiters: dict[int, asyncio.Event] = {}

    def _record_sandbox_ids(self) -> None:
        """Persist active Daytona sandbox IDs (union with any prior IDs) so recycled sandboxes are also swept."""
        if not self.registry_path:
            return
        ids = {
            getattr(r._sbx, "id", None)
            for r in self._runners
            if getattr(r, "_sbx", None) is not None
        }
        ids.discard(None)
        reg = Path(self.registry_path)
        if reg.exists():
            try:
                ids.update(json.loads(reg.read_text(encoding="utf-8")))
            except Exception:
                pass
        try:
            reg.write_text(json.dumps(sorted(ids)), encoding="utf-8")
        except Exception:
            pass

    def _ensure_async_primitives(self) -> None:
        if self._lock is None:
            self._lock = asyncio.Lock()
            self._free_slots = asyncio.Queue()
            for idx in range(self.num_sandboxes):
                self._free_slots.put_nowait(idx)

    def warm_up(self) -> None:
        """Boot all Daytona sandboxes in parallel before rollouts start."""
        if self._warmed:
            return
        with ThreadPoolExecutor(max_workers=self.num_sandboxes) as ex:
            list(ex.map(lambda r: r.start(), self._runners))
        self._record_sandbox_ids()
        self._warmed = True

    async def acquire(self, group_id: int) -> tuple[int, Any]:
        """
        Lease a sandbox slot for `group_id`. All concurrent rollouts of the same
        `group_id` reuse the exact same slot; distinct groups wait if all slots
        are currently occupied.
        """
        self._ensure_async_primitives()
        assert self._lock is not None and self._free_slots is not None

        while True:
            async with self._lock:
                # Case 1: group already holds a slot -> reuse it immediately
                if group_id in self._group_to_slot:
                    slot_idx = self._group_to_slot[group_id]
                    self._slot_refcount[slot_idx] = self._slot_refcount.get(slot_idx, 0) + 1
                    return slot_idx, self._runners[slot_idx]

                # Case 2: another rollout of the SAME group is already waiting for a slot
                waiter = self._group_waiters.get(group_id)
                if waiter is None:
                    # We are the leader for `group_id`: register waiter so siblings coalesce
                    leader_event = asyncio.Event()
                    self._group_waiters[group_id] = leader_event
                    is_leader = True
                else:
                    is_leader = False

            if not is_leader:
                await waiter.wait()
                continue

            # Leader acquires one free sandbox slot (outside self._lock so releases never deadlock!)
            try:
                slot_idx = await self._free_slots.get()
            except BaseException:
                async with self._lock:
                    ev = self._group_waiters.pop(group_id, None)
                    if ev is not None:
                        ev.set()
                raise

            async with self._lock:
                self._group_to_slot[group_id] = slot_idx
                self._slot_refcount[slot_idx] = 1
                ev = self._group_waiters.pop(group_id, None)
                if ev is not None:
                    ev.set()
                return slot_idx, self._runners[slot_idx]

    async def release(self, group_id: int, slot_idx: int) -> None:
        """Decrement refcount for `group_id`; return slot to pool when last rollout finishes."""
        if self._lock is None or self._free_slots is None:
            return
        async with self._lock:
            remaining = self._slot_refcount.get(slot_idx, 1) - 1
            if remaining <= 0:
                self._slot_refcount.pop(slot_idx, None)
                if self._group_to_slot.get(group_id) == slot_idx:
                    self._group_to_slot.pop(group_id, None)
                self._record_sandbox_ids()
                self._free_slots.put_nowait(slot_idx)
            else:
                self._slot_refcount[slot_idx] = remaining

    def close(self) -> None:
        """Destroy all Daytona sandboxes cleanly in parallel."""
        with ThreadPoolExecutor(max_workers=self.num_sandboxes) as ex:
            list(ex.map(lambda r: r.close(), self._runners))
        self._warmed = False
        if self.registry_path:
            try:
                Path(self.registry_path).unlink(missing_ok=True)
            except Exception:
                pass


def _cleanup_registered_sandboxes(registry_path: str, api_key: str) -> None:
    """
    Safety-net cleanup called from the main GPU 1 trainer process in `finally:`.
    If TRL's `AsyncRolloutWorker` terminated its child process before `close()`
    finished deleting Daytona containers, this sweeps ONLY the exact sandbox IDs
    registered by this run so zero sandboxes ever leak.
    """
    reg = Path(registry_path)
    if not reg.exists():
        return
    try:
        ids = json.loads(reg.read_text(encoding="utf-8"))
    except Exception:
        ids = []
    finally:
        reg.unlink(missing_ok=True)

    if not ids or not api_key:
        return

    from daytona import Daytona, DaytonaConfig

    client = Daytona(DaytonaConfig(api_key=api_key))
    id_set = set(ids)
    remaining = [s for s in client.list() if getattr(s, "id", None) in id_set]
    if remaining:
        print(f"[mt-async] Sweeping {len(remaining)} Daytona sandboxes from parent process...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, len(remaining))) as ex:
            list(ex.map(lambda s: client.delete(s), remaining))


# ---------------------------------------------------------------------------
# 2. Multi-Turn Reward Aggregation Helper (shared with unit tests)
# ---------------------------------------------------------------------------

def compute_mt_async_rewards(
    row: dict[str, Any],
    prediction: str,
    submitted: bool,
    tool_calls: int,
    tool_successes: int,
    turns: int,
    max_turns: int,
    sandbox_failed: bool,
    weights: list[float],
) -> tuple[Optional[float], dict[str, float]]:
    """
    Compute all 5 multi-turn metrics (matching `train/mt_rewards.py`) plus their
    weighted scalar training reward.

    Returns:
        (weighted_reward_or_none, metrics_dict)
        - On `sandbox_failed=True`, returns `(None, {})` so TRL marks the rollout
          unscorable (`NaN`) and drops it from the GRPO group baseline.
    """
    if sandbox_failed:
        return None, {}

    denom_turns = max(1, int(max_turns))
    r_correct = score_mt_prediction(row, prediction, submitted, sandbox_failed=False)
    r_correct_f = float(r_correct or 0.0)
    r_submitted = 1.0 if _is_valid_submission(prediction, submitted) else 0.0
    r_tool_used = 1.0 if tool_calls > 0 else 0.0
    r_tool_succ = min(1.0, float(tool_successes) / float(tool_calls)) if tool_calls > 0 else 0.0
    if r_correct_f > 0.0:
        t_clamped = max(1, min(denom_turns, int(turns)))
        r_efficiency = float(denom_turns - t_clamped + 1) / float(denom_turns)
    else:
        r_efficiency = 0.0

    metrics = {
        "reward_correct": r_correct_f,
        "reward_submitted_file": r_submitted,
        "reward_tool_used": r_tool_used,
        "reward_tool_success_rate": r_tool_succ,
        "reward_turn_efficiency": r_efficiency,
    }
    ordered_vals = [
        r_correct_f,
        r_submitted,
        r_tool_used,
        r_tool_succ,
        r_efficiency,
    ]
    total = sum(float(w) * v for w, v in zip(weights, ordered_vals))
    return total, metrics


def _parse_top_logprobs(top_logprobs: Optional[list[Optional[dict[str, float]]]]) -> Optional[list[dict[int, float]]]:
    """Convert vLLM's `return_tokens_as_token_ids=True` top_logprobs dict keys (`'token_id:123'`) to ints."""
    if not top_logprobs:
        return None
    parsed: list[dict[int, float]] = []
    for entry in top_logprobs:
        if not entry:
            parsed.append({})
            continue
        row: dict[int, float] = {}
        for tok_str, lp in entry.items():
            if isinstance(tok_str, int):
                row[tok_str] = float(lp)
            elif ":" in tok_str:
                try:
                    row[int(tok_str.rsplit(":", 1)[-1])] = float(lp)
                except ValueError:
                    pass
        parsed.append(row)
    return parsed


# ---------------------------------------------------------------------------
# 3. TRL 1.19 AsyncGRPO Subclasses (Top-Level Importable for mp.spawn!)
# ---------------------------------------------------------------------------

@dataclass
class SmolDataAsyncGRPOConfig(AsyncGRPOConfig):
    """Extends `trl.AsyncGRPOConfig` with SmolData multi-turn & Daytona settings."""

    mt_max_turns: int = 5
    mt_max_tokens_per_turn: int = 512
    mt_max_tool_output_chars: int = 2500
    mt_max_model_len: int = 4096
    mt_reward_weights: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0, 0.0])

    daytona_num_sandboxes: int = 8
    daytona_workers_per_sandbox: int = 8
    daytona_image: str = "docker.io/savatar101/env-data-agent-train:base"
    sandbox_input_dir: str = "/home/user/input"
    exec_timeout_sec: int = 30
    stage_timeout_sec: int = 120
    daytona_registry_path: str = ""

    # Lookup table mapping `prompt_lookup_key(prompt)` -> task metadata for grading + staging
    prompt_to_row_meta: dict[str, dict[str, Any]] = field(default_factory=dict)


class SmolDataAsyncRolloutLoop(AsyncRolloutLoop):
    """
    Asynchronous multi-turn `bash` rollout loop running inside TRL's spawned
    `AsyncRolloutWorker` process.
    """

    async def setup(self) -> None:
        cfg: SmolDataAsyncGRPOConfig = self.config  # type: ignore[assignment]
        self._slot_manager = AsyncSandboxSlotManager(
            num_sandboxes=cfg.daytona_num_sandboxes,
            registry_path=cfg.daytona_registry_path or None,
            api_key=os.environ.get("DAYTONA_API_KEY", ""),
            hf_token=os.environ.get("HF_TOKEN", ""),
            image=cfg.daytona_image,
            input_dir=cfg.sandbox_input_dir,
            exec_timeout_sec=cfg.exec_timeout_sec,
            stage_timeout_sec=cfg.stage_timeout_sec,
        )
        max_workers = max(4, cfg.daytona_num_sandboxes * cfg.daytona_workers_per_sandbox)
        self._bash_executor = ThreadPoolExecutor(max_workers=max_workers)
        loop = asyncio.get_running_loop()
        print(
            f"[mt-async] Pre-warming {cfg.daytona_num_sandboxes} Daytona sandboxes in rollout worker...",
            flush=True,
        )
        await loop.run_in_executor(self._bash_executor, self._slot_manager.warm_up)
        print(f"[mt-async] {cfg.daytona_num_sandboxes} Daytona sandboxes ready!", flush=True)

    async def close(self) -> None:
        if getattr(self, "_slot_manager", None) is not None:
            print("[mt-async] Tearing down Daytona sandboxes in rollout worker...", flush=True)
            self._slot_manager.close()
            self._slot_manager = None
        if getattr(self, "_bash_executor", None) is not None:
            self._bash_executor.shutdown(wait=False)
            self._bash_executor = None

    async def _generate_turn_bounded(self, prompt_ids: list[int], max_tokens: int):
        """Sample one assistant turn from GPU 0 `vllm serve` via async `/v1/completions`."""
        payload = {
            "model": self._request_model,
            "prompt": prompt_ids,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "cache_salt": f"v{self.model_version}",
            "max_tokens": max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "repetition_penalty": 1.0,
            "n": 1,
            "logprobs": self.num_sampler_logprobs,
            "seed": random.getrandbits(63),
        }
        if self.config.min_p is not None:
            payload["min_p"] = self.config.min_p

        output = await self._retry(
            lambda: self._post("/v1/completions", payload, self.config.vllm_server_timeout),
            max_attempts=30,
            label="vllm /v1/completions",
        )
        choice = output["choices"][0]
        sampler_logprobs = (
            _parse_top_logprobs(choice["logprobs"].get("top_logprobs"))
            if self.num_sampler_logprobs
            else None
        )
        return TurnRecord(
            prompt_ids=prompt_ids,
            output_ids=choice["token_ids"],
            output_log_probs=choice["logprobs"]["token_logprobs"],
            output_sampler_logprobs=sampler_logprobs,
        )

    async def generate_one(self, prompt: list[dict[str, Any]], tools: list[Callable], group_id: int = 0):
        """
        Execute one asynchronous multi-turn `bash` rollout on GPU 0 (vLLM) + Daytona,
        log all 5 multi-turn reward metrics, and return a TRL `Rollout`.
        """
        cfg: SmolDataAsyncGRPOConfig = self.config  # type: ignore[assignment]
        loop = asyncio.get_running_loop()
        eos_id = self.tokenizer.eos_token_id

        key = prompt_lookup_key(prompt)
        meta = cfg.prompt_to_row_meta.get(key)
        if meta is None:
            raise KeyError("Prompt not found in `SmolDataAsyncGRPOConfig.prompt_to_row_meta`.")
        bucket_prefix = meta["bucket_prefix"]

        # Render initial prompt with Qwen2.5 native bash tool schema
        rendered = self.tokenizer.apply_chat_template(
            prompt,
            tools=BASH_TOOL_SCHEMA,
            tokenize=False,
            add_generation_prompt=True,
        )
        current_ids: list[int] = self.tokenizer.encode(rendered, add_special_tokens=False)

        turns: list[Any] = []
        completion_messages: list[dict[str, Any]] = []
        completion_ids: list[int] = []

        rollout_dir = make_rollout_dir()
        touched_sandbox = False
        sandbox_failed = False
        turns_used = 0
        tool_calls_count = 0
        tool_success_count = 0
        tool_failure_count = 0
        prediction = ""
        submitted_file = False

        slot_idx, runner = await self._slot_manager.acquire(group_id)
        try:
            for turn_idx in range(cfg.mt_max_turns):
                rem_completion = cfg.max_completion_length - len(completion_ids)
                rem_context = cfg.mt_max_model_len - len(current_ids) - 4
                turn_budget = min(cfg.mt_max_tokens_per_turn, rem_completion, rem_context)
                if turn_budget <= 8:
                    break

                turn = await self._generate_turn_bounded(current_ids, max_tokens=turn_budget)
                if not turn.output_ids:
                    break

                turns.append(turn)
                completion_ids.extend(turn.output_ids)
                turns_used += 1

                turn_text = self.tokenizer.decode(turn.output_ids, skip_special_tokens=False)
                completion_messages.append({"role": "assistant", "content": turn_text})
                ended_with_eos = turn.output_ids[-1] == eos_id
                commands, had_malformed = parse_bash_tool_calls(turn_text)

                if commands:
                    tool_calls_count += 1
                    touched_sandbox = True
                    joined_cmd = "\n".join(commands)
                    try:
                        out_text, exit_code = await loop.run_in_executor(
                            self._bash_executor,
                            runner.run_bash,
                            bucket_prefix,
                            joined_cmd,
                            rollout_dir,
                            cfg.mt_max_tool_output_chars,
                        )
                    except SandboxUnavailable:
                        sandbox_failed = True
                        tool_failure_count += 1
                        break

                    if exit_code == 0:
                        tool_success_count += 1
                    else:
                        tool_failure_count += 1

                    obs = format_tool_observation(out_text, exit_code)
                    completion_messages.append({"role": "tool", "name": "bash", "content": obs})

                    if turn_idx >= cfg.mt_max_turns - 1:
                        break

                    obs_str = format_qwen_tool_response_turn(obs, ended_with_eos=ended_with_eos)
                    obs_ids = self.tokenizer.encode(obs_str, add_special_tokens=False)
                    next_ids = current_ids + turn.output_ids + obs_ids
                    if len(next_ids) + 16 >= cfg.mt_max_model_len:
                        break
                    current_ids = next_ids

                elif had_malformed:
                    tool_failure_count += 1
                    if turn_idx >= cfg.mt_max_turns - 1:
                        break
                    err_obs = (
                        "Tool call error: invalid JSON or unknown tool name. "
                        'Call bash using: <tool_call>\n{"name": "bash", "arguments": {"command": "..."}}\n</tool_call>'
                    )
                    completion_messages.append({"role": "tool", "name": "bash", "content": err_obs})
                    obs_str = format_qwen_tool_response_turn(err_obs, ended_with_eos=ended_with_eos)
                    obs_ids = self.tokenizer.encode(obs_str, add_special_tokens=False)
                    next_ids = current_ids + turn.output_ids + obs_ids
                    if len(next_ids) + 16 >= cfg.mt_max_model_len:
                        break
                    current_ids = next_ids
                else:
                    # Final natural-language response -> episode done
                    break

            # Read `/workdir/answer.txt` and clean up `/tmp/rollout_*`
            if touched_sandbox and not sandbox_failed:
                try:
                    ans = await loop.run_in_executor(
                        self._bash_executor,
                        runner.read_answer,
                        rollout_dir,
                        True,
                    )
                    touched_sandbox = False
                    if ans is not None and ans != "":
                        prediction = ans
                        submitted_file = True
                except SandboxUnavailable:
                    sandbox_failed = True
        finally:
            if touched_sandbox and not sandbox_failed:
                try:
                    await loop.run_in_executor(
                        self._bash_executor,
                        runner.cleanup_rollout_dir,
                        rollout_dir,
                    )
                except Exception:
                    pass
            await self._slot_manager.release(group_id, slot_idx)

        # Compute weighted training reward + log all 5 multi-turn diagnostics to W&B
        weighted_reward, metrics = compute_mt_async_rewards(
            row=meta,
            prediction=prediction,
            submitted=submitted_file,
            tool_calls=tool_calls_count,
            tool_successes=tool_success_count,
            turns=turns_used,
            max_turns=cfg.mt_max_turns,
            sandbox_failed=sandbox_failed,
            weights=cfg.mt_reward_weights,
        )
        for metric_name, val in metrics.items():
            self._rates[f"rewards/{metric_name}/mean"][0] += val
            self._rates[f"rewards/{metric_name}/mean"][1] += 1
        self._rates["mt/turns_mean"][0] += turns_used
        self._rates["mt/turns_mean"][1] += 1
        self._rates["mt/sandbox_fail_rate"][0] += 1.0 if sandbox_failed else 0.0
        self._rates["mt/sandbox_fail_rate"][1] += 1

        return Rollout(
            completion=completion_messages,
            completion_ids=completion_ids,
            turns=turns,
            tool_call_count=tool_calls_count,
            tool_failure_count=tool_failure_count,
            reward=weighted_reward,
        )


class SmolDataAsyncGRPOTrainer(AsyncGRPOTrainer):
    """TRL 1.19 `AsyncGRPOTrainer` wired to `SmolDataAsyncRolloutLoop`."""

    loop_cls = SmolDataAsyncRolloutLoop


# ---------------------------------------------------------------------------
# 4. Training Entrypoint
# ---------------------------------------------------------------------------

def train_mt_async_grpo(
    cfg: SmolDataConfig,
    model_path: str | None = None,
    vllm_server_url: str | None = None,
    trial: bool = False,
) -> Path:
    """
    Run 2-GPU Asynchronous Multi-Turn GRPO on GPU 1 against GPU 0's `vllm serve`.
    Returns path to the saved Stage 2 LoRA adapter (`final_lora`).
    """
    from peft import LoraConfig
    from transformers import AutoTokenizer

    start_model = model_path or cfg.sft_merged_dir
    server_url = vllm_server_url or f"http://{cfg.async_vllm_host}:{cfg.async_vllm_port}"

    max_steps = 3 if trial else cfg.mt_max_steps
    num_tasks = 24 if trial else cfg.num_train_tasks
    num_generations = 4 if trial else cfg.num_generations
    batch_size = 8 if trial else cfg.async_per_device_batch_size
    grad_accum = 1 if trial else cfg.gradient_accumulation_steps
    max_turns = min(3, cfg.mt_max_turns) if trial else cfg.mt_max_turns
    num_sandboxes = 2 if trial else cfg.async_num_sandboxes
    max_concurrent = (num_sandboxes * num_generations) if trial else cfg.async_max_concurrent_rollouts
    max_staleness = 2 if trial else cfg.async_max_staleness
    run_name = f"{cfg.async_wandb_run_name}-trial" if trial else cfg.async_wandb_run_name
    use_wandb = bool(cfg.wandb_api_key or os.environ.get("WANDB_API_KEY"))

    # In --trial smoke mode only (e.g. starting from a 3-step SFT checkpoint where accuracy=0%),
    # add a small 0.05 weight on `reward_tool_success_rate` so non-zero group variance exercises
    # real GPU 1 gradient steps + HTTP LoRA hot-swaps to GPU 0 (`v0 -> v1 -> v2 -> v3`).
    # Full training uses `cfg.mt_reward_weights` (pure accuracy `[1.0, 0.0, 0.0, 0.0, 0.0]` by default).
    reward_weights = [1.0, 0.05, 0.0, 0.05, 0.0] if trial else list(cfg.mt_reward_weights)

    os.environ["WANDB_PROJECT"] = cfg.wandb_project
    os.environ.setdefault("WANDB_LOG_MODEL", "false")

    print(f"[mt-async] Loading {cfg.dataset_name} ({num_tasks} tasks, mode={cfg.order_mode})...", flush=True)
    train_ds = load_smoldata_split(
        dataset_name=cfg.dataset_name,
        split="train",
        order_mode=cfg.order_mode,
        difficulty_filter=cfg.difficulty_filter,
        num_tasks=num_tasks,
        seed=cfg.seed,
        prompt_builder=lambda row: build_mt_prompt(row, input_dir=cfg.sandbox_input_dir),
    )

    prompt_to_row_meta: dict[str, dict[str, Any]] = {}
    for row in train_ds:
        prompt_to_row_meta[prompt_lookup_key(row["prompt"])] = {
            "bucket_prefix": row["bucket_prefix"],
            "answer": row["answer"],
            "reward_mode": row["reward_mode"],
            "atol": row["atol"],
            "rtol": row["rtol"],
            "task_id": row["task_id"],
        }

    print(f"[mt-async] Loading tokenizer from: {start_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(start_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    registry_path = f"/tmp/smoldata_daytona_ids_{uuid4().hex[:10]}.json"

    warmup_steps = 0 if trial else max(1, int(round(0.05 * max_steps)))

    training_args = SmolDataAsyncGRPOConfig(
        output_dir=cfg.async_output_dir,
        dtype="bfloat16",
        bf16=True,
        gradient_checkpointing=True,
        learning_rate=cfg.mt_learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_generations,
        max_completion_length=cfg.mt_max_completion_length,
        max_steps=max_steps,
        temperature=cfg.temperature,
        top_p=1.0,  # Keeps vLLM on `/v1/completions` (compatible with vllm 0.19.1)
        top_k=0,
        vllm_server_base_url=server_url,
        vllm_server_timeout=600.0,
        max_concurrent_rollouts=max_concurrent,
        max_staleness=max_staleness,
        weight_sync_steps=cfg.async_weight_sync_steps,
        score_centering=cfg.async_score_centering,
        num_sampler_logprobs=cfg.async_num_sampler_logprobs,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        log_completions=True,
        report_to="wandb" if use_wandb else "none",
        run_name=run_name,
        # SmolData multi-turn + Daytona fields forwarded to spawned AsyncRolloutWorker
        mt_max_turns=max_turns,
        mt_max_tokens_per_turn=cfg.mt_max_tokens_per_turn,
        mt_max_tool_output_chars=cfg.mt_max_tool_output_chars,
        mt_max_model_len=4096,
        mt_reward_weights=reward_weights,
        daytona_num_sandboxes=num_sandboxes,
        daytona_workers_per_sandbox=cfg.workers_per_sandbox,
        daytona_image=cfg.daytona_image,
        sandbox_input_dir=cfg.sandbox_input_dir,
        exec_timeout_sec=cfg.exec_timeout_sec,
        stage_timeout_sec=cfg.stage_timeout_sec,
        daytona_registry_path=registry_path,
        prompt_to_row_meta=prompt_to_row_meta,
    )

    print(
        f"[mt-async] Starting 2-GPU AsyncGRPOTrainer "
        f"(model={start_model}, vllm={server_url}, steps={max_steps}, "
        f"train_batch={batch_size}, G={num_generations}, max_concurrent={max_concurrent}, "
        f"sandboxes={num_sandboxes}, max_staleness={max_staleness})...",
        flush=True,
    )

    final_lora_dir = Path(cfg.async_output_dir) / "final_lora"
    try:
        trainer = SmolDataAsyncGRPOTrainer(
            model=start_model,
            reward_funcs=None,  # Rewards come from `Rollout.reward` + 5 metrics logged via `_rates`
            args=training_args,
            train_dataset=train_ds,
            processing_class=tokenizer,
            peft_config=peft_config,
        )

        trainer.train()

        final_lora_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_lora_dir))
        tokenizer.save_pretrained(str(final_lora_dir))
        print(f"[mt-async] Saved 2-GPU Async GRPO LoRA adapter -> {final_lora_dir}", flush=True)
    finally:
        _cleanup_registered_sandboxes(registry_path, cfg.daytona_api_key or os.environ.get("DAYTONA_API_KEY", ""))

    return final_lora_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="2-GPU Async Multi-Turn GRPO on SmolDataEnvs.")
    parser.add_argument("--model", default=None, help="Starting checkpoint (merged SFT dir or HF repo).")
    parser.add_argument("--vllm-url", default=None, help="Base URL of GPU 0 vLLM server.")
    parser.add_argument("--trial", action="store_true", help="Run a quick 3-step 2-GPU smoke test.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--num-sandboxes", type=int, default=None)
    parser.add_argument("--max-staleness", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--order-mode", choices=["curriculum", "shuffled"], default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    if args.max_steps is not None:
        cfg.mt_max_steps = args.max_steps
    if args.num_tasks is not None:
        cfg.num_train_tasks = args.num_tasks
    if args.batch_size is not None:
        cfg.async_per_device_batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = args.grad_accum
    if args.max_turns is not None:
        cfg.mt_max_turns = args.max_turns
    if args.num_sandboxes is not None:
        cfg.async_num_sandboxes = args.num_sandboxes
        cfg.async_max_concurrent_rollouts = args.num_sandboxes * cfg.num_generations
    if args.max_staleness is not None:
        cfg.async_max_staleness = args.max_staleness
    if args.lr is not None:
        cfg.mt_learning_rate = args.lr
    if args.order_mode is not None:
        cfg.order_mode = args.order_mode
    if args.output_dir is not None:
        cfg.async_output_dir = args.output_dir

    train_mt_async_grpo(
        cfg,
        model_path=args.model,
        vllm_server_url=args.vllm_url,
        trial=args.trial,
    )


if __name__ == "__main__":
    main()

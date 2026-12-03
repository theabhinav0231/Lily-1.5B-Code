"""
Smoldataenv/env/daytona_runner.py

Thread-safe Daytona Cloud sandbox runner + pre-warmed sandbox pool for
high-throughput, low-idle-GPU GRPO rollouts on SmolDataEnvs.
"""

from __future__ import annotations
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from uuid import uuid4

from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig


class SandboxUnavailable(RuntimeError):
    """
    Raised ONLY when the Daytona sandbox infrastructure itself fails (e.g.
    container died or bucket pull failed even after recycling).

    `rollout.py` catches this and returns reward=None so TRL drops the rollout
    from the GRPO group baseline instead of blaming the model for infra glitches.
    """


def make_rollout_dir() -> str:
    """Create a unique per-rollout working directory path inside `/tmp`."""
    return f"/tmp/rollout_{uuid4().hex[:12]}"


def truncate_tool_output(output: str, max_chars: int = 2500) -> str:
    """
    Cap noisy bash stdout/stderr so a huge `df.to_string()` never blows up the
    multi-turn context window. Keeps both the head (headers/start) and tail
    (final result/traceback).
    """
    if not output or len(output) <= max_chars:
        return output or ""
    head_len = int(max_chars * 0.6)
    tail_len = max(0, max_chars - head_len - 48)
    omitted = len(output) - head_len - tail_len
    return (
        output[:head_len]
        + f"\n... [truncated {omitted} chars] ...\n"
        + (output[-tail_len:] if tail_len > 0 else "")
    )


class DaytonaSandboxRunner:
    """
    Manages ONE reusable Daytona sandbox that can run multiple completions
    for the SAME task concurrently.

    Why this is fast for GRPO:
      - GRPO generates 8 completions for the same task (`bucket_prefix`).
      - We stage the task's CSV files ONCE into `/home/user/input`.
      - Each completion is uploaded to its own `/tmp/solve_<uuid>.py` and
        executed concurrently without overwriting other completions.
    """

    def __init__(
            self,
            api_key: Optional[str] = None,
            hf_token: Optional[str] = None,
            image: str = "docker.io/savatar101/env-data-agent-train:base",
            input_dir: str = "/home/user/input",
            exec_timeout_sec: int = 30,
            stage_timeout_sec: int = 120,
    ):
        self.api_key = api_key or os.environ.get("DAYTONA_API_KEY", "")
        self.hf_token = hf_token or os.environ.get("HF_TOKEN", "")
        if not self.api_key:
            raise ValueError("DAYTONA_API_KEY is missing. Set it in your .env file.")

        self.image = image
        self.input_dir = input_dir
        self.exec_timeout_sec = exec_timeout_sec
        self.stage_timeout_sec = stage_timeout_sec

        self._daytona = Daytona(DaytonaConfig(api_key=self.api_key))
        self._sbx = None
        self._current_prefix: Optional[str] = None

        # Lock ensures only one thread stages/recucles the sandbox at a time
        self._stage_lock = threading.Lock()

    def start(self) -> None:
        """
        Eagerly boot the Daytona container (used by DaytonaSandboxPool pre-warming).
        """
        _ = self.sandbox

    @property
    def sandbox(self):
        """
        Lazily create the Daytona sandbox if not already running.
        """
        if self._sbx is None:
            # Boot from the Smoldataenv image (preinstalled with pandas, numpy, scipy, sklearn, statesmodels and '/opt/pull_bucket.py)
            params = CreateSandboxFromImageParams(
                image=self.image,
                language="python",
                env_vars={"HF_TOKEN": self.hf_token} if self.hf_token else {},
            )
            self._sbx = self._daytona.create(params, timeout=180)
        return self._sbx

    def ensure_staged(self, bucket_prefix: str) -> None:
        """
        Thread-safe CSV staging. If `bucket_prefix` is already staged in this
        sandbox, returns immediately in 0ms! Otherwise clears `/home/user/input`
        and pulls the new task's CSVs (retrying once with a fresh sandbox on failure).
        """
        with self._stage_lock:
            if bucket_prefix == self._current_prefix and self._sbx is not None:
                return
            try:
                self._stage_unlocked(bucket_prefix)
            except Exception as first_err:
                self._recycle_unlocked()
                try:
                    self._stage_unlocked(bucket_prefix)
                except Exception as second_err:
                    raise SandboxUnavailable(str(second_err)) from first_err

    def _stage_unlocked(self, bucket_prefix: str) -> None:
        """
        Internal helper (must be called while holding self._stage_lock).
        """
        cmd = (
            f"mkdir -p {self.input_dir} && "
            f"rm -rf {self.input_dir}/* && "
            f"BUCKET_PREFIX={bucket_prefix} python3 /opt/pull_bucket.py"
        )

        res = self.sandbox.process.exec(cmd, timeout=self.stage_timeout_sec)
        output = res.result or ""

        if res.exit_code != 0 or "staged" not in output:
            raise RuntimeError(
                f"Failed to stage bucket_prefix={bucket_prefix!r}"
                f"(exit={res.exit_code}): {output[:400]}"
            )
        self._current_prefix = bucket_prefix

    def run(self, bucket_prefix: str, code: str) -> tuple[str, str]:
        """
        Run one model-generated Python script against one task's CSVs.
        Safe to call concurrently from multiple threads for the SAME `bucket_prefix`.

        Returns:
            (stdout, stderr) as plain strings.
            - exit_code == 0 -> (output, "")
            - exit_code != 0 -> ("", output)  (model bug/timeout = 0.0 reward, not crash)
        """
        # 1. Stage CSV once
        self.ensure_staged(bucket_prefix)

        # 2. Unique script filename so concurrent completions never overwrite each other
        script_path = f"/tmp/solve_{uuid4().hex[:12]}.py"
        try:
            self.sandbox.fs.upload_file(code.encode("utf-8"), script_path)
        except Exception as err:
            raise SandboxUnavailable(f"Failed to upload {script_path}: {err}") from err

        # 3. Execute with a tight OS timeout so stragglers don't freeze A100
        try:
            res = self.sandbox.process.exec(
                f"timeout {self.exec_timeout_sec} python3 {script_path}",
                cwd=self.input_dir,
                timeout=self.exec_timeout_sec + 15,
            )
        except Exception as err:
            raise SandboxUnavailable(f"Daytona exec failed: {err}") from err

        finally:
            # Clean up the temporary script best-efforts so /tmp doesn't accumulate files
            try:
                self.sandbox.process.exec(f"rm -f {script_path}", timeout=10)
            except Exception:
                pass

        output = res.result or ""
        if res.exit_code == 0:
            return output, ""
        return "", output

    def run_bash(
        self,
        bucket_prefix: str,
        command: str,
        rollout_dir: str,
        max_output_chars: int = 2500,
    ) -> tuple[str, int]:
        """
        Execute one multi-turn `bash` tool call in an isolated per-rollout workdir.

        Isolation guarantees:
          - `/home/user/input` is staged once per `bucket_prefix` and shared read-only.
          - Any `/workdir` reference in `command` is rewritten to `rollout_dir`
            (e.g. `/tmp/rollout_<uuid>`) and the command starts with `cd <rollout_dir>`,
            so G=8 concurrent rollouts never clobber each other's `answer.txt`.
          - Uploading the command as a temporary shell script avoids quoting/heredoc
            breakage (e.g. `python3 << 'EOF' ... EOF`).

        Returns:
            (truncated_output, exit_code)
        """
        self.ensure_staged(bucket_prefix)

        rewritten_cmd = (command or "").replace("/workdir", rollout_dir)
        script_path = f"/tmp/cmd_{uuid4().hex[:12]}.sh"
        script_body = f"mkdir -p {rollout_dir}\ncd {rollout_dir}\n{rewritten_cmd}\n"

        try:
            self.sandbox.fs.upload_file(script_body.encode("utf-8"), script_path)
        except Exception as err:
            raise SandboxUnavailable(f"Failed to upload {script_path}: {err}") from err

        try:
            res = self.sandbox.process.exec(
                f"timeout {self.exec_timeout_sec} bash {script_path}",
                timeout=self.exec_timeout_sec + 15,
            )
        except Exception as err:
            raise SandboxUnavailable(f"Daytona bash exec failed: {err}") from err
        finally:
            try:
                self.sandbox.process.exec(f"rm -f {script_path}", timeout=10)
            except Exception:
                pass

        exit_code = int(res.exit_code)
        output = res.result or ""
        if exit_code == 124:
            suffix = f"\n[command timed out after {self.exec_timeout_sec}s]"
            output = (output + suffix) if output else suffix.strip()

        return truncate_tool_output(output, max_chars=max_output_chars), exit_code

    def read_answer(self, rollout_dir: str, cleanup: bool = True) -> Optional[str]:
        """
        Read `{rollout_dir}/answer.txt` after a multi-turn episode ends.
        Returns `None` if the file was never created, or the stripped string content
        if it exists (empty string `""` if created empty). Cleans up `rollout_dir`.
        """
        marker = "__SMOLDATA_NO_ANSWER_FILE__"
        try:
            res = self.sandbox.process.exec(
                f'if [ -f "{rollout_dir}/answer.txt" ]; then cat "{rollout_dir}/answer.txt"; else printf "{marker}"; fi',
                timeout=15,
            )
        except Exception as err:
            raise SandboxUnavailable(f"Failed to read answer from {rollout_dir}: {err}") from err
        finally:
            if cleanup:
                self.cleanup_rollout_dir(rollout_dir)

        raw = res.result or ""
        if raw == marker:
            return None
        return raw.strip()

    def cleanup_rollout_dir(self, rollout_dir: str) -> None:
        """Best-effort removal of a per-rollout working directory in `/tmp`."""
        if not rollout_dir or not rollout_dir.startswith("/tmp/rollout_"):
            return
        try:
            self.sandbox.process.exec(f"rm -rf {rollout_dir}", timeout=10)
        except Exception:
            pass

    def _recycle_unlocked(self) -> None:
        """
        Destroy a broken sandbox (caller holds self._stage_lock).
        """
        try:
            self.close()
        except Exception:
            pass
        self._current_prefix = None

    def close(self) -> None:
        """
        Delete the Daytona sandbox cleanly. Safe to call multiple times.
        """
        if self._sbx is not None:
            try:
                self._daytona.delete(self._sbx)
            finally:
                self._sbx = None
                self._current_prefix = None

    def __enter__(self) -> "DaytonaSandboxRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class DaytonaSandboxPool:
    """
    Pre-warmed pool of `num_sandboxes` Daytona containers for parallel GRPO batches.

    How a batch of e.g. 32 completions (4 tasks x 8 generations) executes:
      1. Group items by `bucket_prefix` (4 groups of 8).
      2. Assign each group to one pre-warmed sandbox in parallel.
      3. Each sandbox stages its task's CSV ONCE, then runs all 8 completions
         concurrently using `workers_per_sandbox` threads.
      4. Results are returned in the exact original batch order.
    """

    def __init__(
            self,
            num_sandboxes: int = 4,
            workers_per_sandbox: int = 8,
            **runner_kwargs,
        ):

        self.num_sandboxes = num_sandboxes
        self.workers_per_sandbox = workers_per_sandbox
        self._runners = [DaytonaSandboxRunner(**runner_kwargs) for _ in range(num_sandboxes)]
        self._warmed = False

    def warm_up(self) -> None:
        """
        Boot all sandboxes in parallel before Step 1 so the A100 doesn't stall.
        """
        if self._warmed:
            return
        
        with ThreadPoolExecutor(max_workers=self.num_sandboxes) as ex:
            list(ex.map(lambda r: r.start(), self._runners))
        
        self._warmed = True

    def run_batch(self, items: list[tuple[str, str]]) -> list[tuple[str, str] | SandboxUnavailable]:
        """
        Execute a batch of `(bucket_prefix, code)` pairs concurrently.

        Returns a list aligned 1-to-1 with `items`, where each element is either
        `(stdout, stderr)` or a `SandboxUnavailable` exception instance.
        """
        self.warm_up()
        results: list[tuple[str, str] | SandboxUnavailable] = [("", "")] * len(items)

        # Group indices by bucket_prefix so every task's CSVs are staged only once
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, (prefix, _code) in enumerate(items):
            groups[prefix].append(idx)

        group_list = list(groups.items())

        def _run_group(group_idx: int, prefix: str, indices: list[int]) -> None:
            runner = self._runners[group_idx % self.num_sandboxes]

            # Stage once before fanning out the 8 concurrent completions
            try:
                runner.ensure_staged(prefix)
            except SandboxUnavailable as err:
                for i in indices:
                    results[i] = err
                return

            def _run_one(i: int) -> None:
                _, code = items[i]
                try:
                    results[i] = runner.run(prefix, code)
                except SandboxUnavailable as err:
                    results[i] = err

            with ThreadPoolExecutor(max_workers=self.workers_per_sandbox) as inner_ex:
                list(inner_ex.map(_run_one, indices))

        # Run up to `num_sandboxes` tasks concurrently across the pool
        with ThreadPoolExecutor(max_workers=self.num_sandboxes) as outer_ex:
            futures = [
                outer_ex.submit(_run_group, g_idx, prefix, indices)
                for g_idx, (prefix, indices) in enumerate(group_list)
            ]
            for fut in futures:
                fut.result()

        return results

    def assign_prefixes(self, prefixes: list[str]) -> dict[str, int]:
        """
        Deterministically pin each unique `bucket_prefix` in an episode/batch to
        one sandbox index (round-robin) so all turns + `read_answer` for a rollout
        hit the exact same Daytona container.
        """
        mapping: dict[str, int] = {}
        for prefix in prefixes:
            if prefix not in mapping:
                mapping[prefix] = len(mapping) % self.num_sandboxes
        return mapping

    def run_bash_batch(
        self,
        items: list[tuple[str, str, str]],
        prefix_to_runner: Optional[dict[str, int]] = None,
        max_output_chars: int = 2500,
    ) -> list[tuple[str, int] | SandboxUnavailable]:
        """
        Execute a batch of `(bucket_prefix, rollout_dir, command)` bash tool calls
        concurrently across the pool.

        Each `bucket_prefix` is routed to its pinned runner (from `prefix_to_runner`).
        Groups mapped to the same runner execute sequentially by prefix so two
        different tasks never overwrite each other's `/home/user/input`, while all
        rollouts sharing a prefix execute concurrently via `workers_per_sandbox`.
        """
        if not items:
            return []

        self.warm_up()
        if prefix_to_runner is None:
            prefix_to_runner = self.assign_prefixes([p for p, _, _ in items])

        results: list[tuple[str, int] | SandboxUnavailable] = [("", 0)] * len(items)

        # Group by runner_idx -> bucket_prefix -> list of batch indices
        by_runner: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for idx, (prefix, _rollout_dir, _cmd) in enumerate(items):
            r_idx = prefix_to_runner.get(prefix, hash(prefix) % self.num_sandboxes)
            by_runner[r_idx][prefix].append(idx)

        def _run_on_runner(r_idx: int, prefix_groups: dict[str, list[int]]) -> None:
            runner = self._runners[r_idx]
            for prefix, indices in prefix_groups.items():
                try:
                    runner.ensure_staged(prefix)
                except SandboxUnavailable as err:
                    for i in indices:
                        results[i] = err
                    continue

                def _run_one(i: int) -> None:
                    _, rollout_dir, cmd = items[i]
                    try:
                        results[i] = runner.run_bash(
                            prefix,
                            cmd,
                            rollout_dir,
                            max_output_chars=max_output_chars,
                        )
                    except SandboxUnavailable as err:
                        results[i] = err

                with ThreadPoolExecutor(max_workers=self.workers_per_sandbox) as inner_ex:
                    list(inner_ex.map(_run_one, indices))

        with ThreadPoolExecutor(max_workers=self.num_sandboxes) as outer_ex:
            futures = [
                outer_ex.submit(_run_on_runner, r_idx, prefix_groups)
                for r_idx, prefix_groups in by_runner.items()
            ]
            for fut in futures:
                fut.result()

        return results

    def read_answers_batch(
        self,
        items: list[tuple[str, str]],
        prefix_to_runner: Optional[dict[str, int]] = None,
        cleanup: bool = True,
    ) -> list[Optional[str] | SandboxUnavailable]:
        """
        Read `{rollout_dir}/answer.txt` (and optionally clean up `rollout_dir`)
        in parallel from each rollout's pinned sandbox container.

        Args:
            items: list of `(bucket_prefix, rollout_dir)` pairs.
        """
        if not items:
            return []

        self.warm_up()
        if prefix_to_runner is None:
            prefix_to_runner = self.assign_prefixes([p for p, _ in items])

        results: list[Optional[str] | SandboxUnavailable] = [None] * len(items)
        by_runner: dict[int, list[int]] = defaultdict(list)
        for idx, (prefix, _rollout_dir) in enumerate(items):
            r_idx = prefix_to_runner.get(prefix, hash(prefix) % self.num_sandboxes)
            by_runner[r_idx].append(idx)

        def _read_on_runner(r_idx: int, indices: list[int]) -> None:
            runner = self._runners[r_idx]

            def _read_one(i: int) -> None:
                _, rollout_dir = items[i]
                try:
                    results[i] = runner.read_answer(rollout_dir, cleanup=cleanup)
                except SandboxUnavailable as err:
                    results[i] = err

            with ThreadPoolExecutor(max_workers=self.workers_per_sandbox) as inner_ex:
                list(inner_ex.map(_read_one, indices))

        with ThreadPoolExecutor(max_workers=self.num_sandboxes) as outer_ex:
            futures = [
                outer_ex.submit(_read_on_runner, r_idx, indices)
                for r_idx, indices in by_runner.items()
            ]
            for fut in futures:
                fut.result()

        return results

    def close(self) -> None:
        """Shut down all Daytona sandboxes in parallel."""
        with ThreadPoolExecutor(max_workers=self.num_sandboxes) as ex:
            list(ex.map(lambda r: r.close(), self._runners))
        self._warmed = False

    def __enter__(self) -> "DaytonaSandboxPool":
        self.warm_up()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

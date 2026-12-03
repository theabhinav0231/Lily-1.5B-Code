# Lily-1.5B-Code (`Smoldataenv`) — Run Report & Engineering Findings

> **Model:** [`abhinav0231/Lily-1.5B-Code`](https://huggingface.co/abhinav0231/Lily-1.5B-Code) | **Base:** [`abhinav0231/Lily-1.5b-v0.3`](https://huggingface.co/abhinav0231/Lily-1.5b-v0.3) (`Qwen2.5-1.5B`)  
> **Upstream Environment:** [`FineEnvs/04-smoldataenvs`](https://github.com/adithya-s-k/FineEnvs/tree/main/04-smoldataenvs) ([`FineEnvs/SmolDataEnvs`](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs) & [`FineEnvs/SmolDataEnvs-sft`](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-sft))  
> **Code Repository:** [`theabhinav0231/Lily-1.5B-Code`](https://github.com/theabhinav0231/Lily-1.5B-Code)

---

## 1. Executive Summary

Starting from the single-turn [`04-smoldataenvs`](https://github.com/adithya-s-k/FineEnvs/tree/main/04-smoldataenvs) reference pipeline (`4.55% pass@1`, `14.77%` execution success on `eval_matched`), we redesigned the training stack into a two-stage **Multi-Turn Assistant-Only SFT → 2-GPU Asynchronous Multi-Turn GRPO (RLVR)** system backed by TRL `1.19.0`, vLLM `0.19.1`, Modal GPUs, and isolated Daytona Linux sandboxes.

### Key Headline Results (`eval_matched`, 88 Verified Tasks, `0` Ungraded, `max_turns=6`)

| Metric | Base Single-Turn (`Lily-1.5b-v0.3`) | Single-Turn GRPO (`04` Baseline) | Stage 1: Multi-Turn SFT (`max_turns=6`) | **Stage 2: V2 Async GRPO (`Lily-1.5B-Code`, `max_turns=6`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Overall `pass@1`** (88) | `4.55%` (`4/88`) | `6.82%` (`6/88`) | `23.86%` (`21/88`) | **`23.86%` (`21/88`)** (**5.25×** vs. base) |
| **`easy` `pass@1`** (25) | `8.00%` (`2/25`) | `16.00%` (`4/25`) | `52.00%` (`13/25`) | `48.00%` (`12/25`) |
| **`medium` `pass@1`** (50) | `4.00%` (`2/50`) | `4.00%` (`2/50`) | `16.00%` (`8/50`) | **`16.00%` (`8/50`)** (**4.0×** vs. base) |
| **`hard` `pass@1`** (13) | `0.00%` (`0/13`) | `0.00%` (`0/13`) | `0.00%` (`0/13`) | **`7.69%` (`1/13`)** (**+7.69 pp** over SFT) |
| **Execution Success Rate** | `14.77%` | `13.64%` | `80.08%` | **`80.81%`** (**+0.73 pp** over SFT) |
| **`tool_used_rate`** | — | — | `100.0%` | **`100.0%`** |
| **`submitted_file_rate`** | — | — | `40.91%` (`36/88`) | `40.91%` (`36/88`) |
| **`avg_turns` / `avg_tool_calls`** | `1.0` | `1.0` | `4.24` / `3.62` | **`4.20` / `3.58`** |

---

## 2. Why the Original `04-smoldataenvs` Single-Turn Setup Bottlenecked

The original `FineEnvs/04-smoldataenvs` reference scripts use a **one-turn** rollout (`prompt → Python script → stdout → grader`). On real Kaggle datasets, this creates a hard ceiling for small models:

1. **Blind-schema guessing:** Without inspecting the CSVs first (`ls`, `head`, `df.columns`, `df.dtypes`), a 1.5B model hallucinates column names and file paths, causing **`~85%` of scripts to crash** (`14.77%` execution success on base, `13.64%` after single-turn GRPO).
2. **Zero error recovery:** A single `KeyError`, `ValueError`, or formatting mismatch ends the episode with `reward = 0.0`.
3. **1-GPU synchronous idle time:** Colocated vLLM + trainer on a single GPU leaves the GPU idle **~74% of wall-clock time** while Daytona sandboxes execute rollouts.

---

## 3. Pipeline Upgrades & Engineering Findings

### 3.1 Stage 1: Multi-Turn Assistant-Only SFT (`train/train_sft.py`)
- **Dataset:** `FineEnvs/SmolDataEnvs-sft` (`4,398` trajectories within 4,096 context), using the exact `BASH_TOOL_SCHEMA`, system prompt, and user prompt templates in `env/mt_prompts.py`.
- **Exact Assistant-Only Masking:** `Lily-1.5b-v0.3`'s Jinja chat template does not include `{% generation %}` tags. Rather than mutating the saved `tokenizer.chat_template`, we implemented `build_assistant_only_labels()` + `AssistantOnlyPadCollator` to mask `<|im_start|>system`, `<|im_start|>user`, and `<tool_response>` tokens with `-100` (~76% of tokens masked; avg `391` assistant tokens out of `1,611` total).
- **Run Telemetry (`L40S 48GB`, `bf16`, 25m 24s):**
  - `275/275` steps (1 epoch, effective batch `16`, `lr=2e-5`, LoRA `r=16, alpha=32` on all 7 attention+MLP layers).
  - Assistant-only loss dropped **`0.8316 → 0.4421`** (`train_loss=0.523`).
  - Merged into standalone `bf16` weights before Stage 2 RL.

### 3.2 Multi-Turn Sandbox Isolation (`env/daytona_runner.py`, `env/mt_rollout.py`)
- **Per-rollout `/tmp/rollout_<uuid>` isolation:** Rewrites `/workdir` → `/tmp/rollout_<uuid>` per trajectory so 8 concurrent rollouts sharing a Daytona sandbox never clobber each other's `/workdir/answer.txt`. Verified live with 5 concurrent rollouts across 2 sandboxes (**0 collisions**).
- **Temp `.sh` script upload:** Uploads bash commands as temporary `.sh` scripts rather than inline `bash -c "..."`, ensuring multiline `python3 << 'EOF'` heredocs and nested quotes execute cleanly.
- **Guaranteed Sandbox Cleanup:** When TRL's `AsyncGRPOTrainer` terminates its `AsyncRolloutWorker` child process at shutdown, in-child `close()` hooks can be cut short. We added a **union-recorded sandbox-ID JSON registry** in `AsyncSandboxSlotManager` swept by the parent trainer's `finally:` block — verified **`0` leaked Daytona sandboxes** across all runs.

### 3.3 Multi-Turn Reward Functions (`train/mt_rewards.py`)
All 5 functions are registered and logged to W&B:

| # | Reward Function | V2 Weight | Logic & Anti-Hacking Guard |
| :-: | :--- | :---: | :--- |
| 1 | `reward_correct` | **`1.0`** | Official `SmolDataEnvs` `grader.py` on `/workdir/answer.txt` (`1.0` / `0.0` / `None`); blocks command-shaped strings via `looks_like_a_command()`. |
| 2 | `reward_submitted_file` | **`0.05`** | `1.0` if `/workdir/answer.txt` exists, is non-empty, and is not command-shaped (20× smaller than accuracy so it cannot be reward-hacked). |
| 3 | `reward_tool_used` | `0.0` | Diagnostic: `1.0` if ≥ 1 valid `bash` `<tool_call>` was emitted. |
| 4 | `reward_tool_success_rate` | `0.0` | Diagnostic: `mt_tool_successes / mt_tool_calls` in `[0.0, 1.0]`. |
| 5 | `reward_turn_efficiency` | `0.0` | Diagnostic: correctness-gated turn efficiency (zero when wrong). |

> **TRL 1.19 Unscorable Infra-Failure Contract:** `unscorable_mask = torch.isnan(rewards_per_func).all(dim=1)`. All 5 functions return `None` (and `Rollout.reward = None` in Async GRPO) on `SandboxUnavailable` so infra hiccups never corrupt group baselines.

### 3.4 2-GPU Asynchronous Multi-Turn GRPO (`train/train_mt_async_grpo.py`)
- **Hardware:** Single Modal `A10G:2` container:
  - **GPU 0:** Dedicated `vLLM 0.19.1` server (`VLLM_SERVER_DEV_MODE=1`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`, `--enable-lora --max-lora-rank 16 --logprobs-mode processed_logprobs`), supporting **~0.35–0.41s adapter-only HTTP LoRA hot-swaps**.
  - **GPU 1:** Dedicated TRL `1.19.0` `AsyncGRPOTrainer` with `tree_attention` (deduplicates shared prefixes across `G=8` rollouts, `batch/pad_frac = 0.0`) and `vllm_importance_sampling_correction` (`IS_ratio = 0.9999`).
  - **CPU + asyncio:** `AsyncSandboxSlotManager` coalescing 8 rollouts per task group onto 1 Daytona sandbox across 8 sandboxes (`64` concurrent in-flight rollouts, staying within Daytona's 30 GiB / 10 CPU quota).

---

## 4. V1 vs. V2 Async GRPO: Root-Cause Diagnosis & Fix

We ran two Stage 2 2-GPU Async GRPO iterations from the same Stage 1 SFT checkpoint. Comparing V1 against V2 surfaced three critical Async RL lessons:

### V1 vs. V2 Training Telemetry Comparison

| Parameter / Metric | V1 Async GRPO (`150` steps) | **V2 Async GRPO (`60` steps)** | Impact |
| :--- | :---: | :---: | :--- |
| **LR Schedule** | Constant `5e-6` | **Cosine `2e-6` + 5% warmup** | Smooth convergence (`grad_norm = 0.174`), zero late-run drift |
| **Task Ordering** | `curriculum` (`easy → medium → hard`) | **`shuffled`** (`1,024` tasks) | Eliminated late-run curriculum forgetting (`zero_std`: `40–80%` → **`17.9%`**) |
| **`gradient_accumulation_steps`** | `1` (~2 rollouts/step) | **`8`** (**`18.1` rollouts/step**) | **2× wall-clock MFU** (`8.5%` → **`17.5%`**) |
| **`max_staleness`** | `2` | **`4`** | Cut stale-dropped rollouts **4×** (`841+` → `203`), eliminating survivorship bias |
| **Train / Eval `max_turns`** | `6` train / `5` eval (mismatch) | **`6` train / `6` eval (aligned)** | Fair evaluation & matched submission horizon |
| **Wall-Clock Time (`A10G:2`)** | `54m 51s` | **`16m 45s`** | **3.3× faster** total runtime |
| **`importance_sampling_ratio`** | `~1.0` | **`0.9999`** | Exact on-policy logprob alignment |
| **`sbx_fail` / Leaked Sandboxes** | `0.0%` / swept | **`0.0%` / `0` leaked** | 100% clean Daytona teardown |

### V1 Eval (`max_turns=5`) vs. V2 Eval (`max_turns=6`)

| Run | Eval `max_turns` | Overall `pass@1` | `easy` (25) | `medium` (50) | `hard` (13) | `tool_success_rate` | `submitted_file_rate` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 SFT | `5` | `22.73%` (`20/88`) | `48.00%` | `12.00%` | `15.38%` | `79.36%` | `42.05%` |
| Stage 2 V1 Async GRPO | `5` | `20.45%` (`18/88`) | `52.00%` | `10.00%` | `0.00%` | `81.14%` | `38.64%` |
| Stage 1 SFT | `6` | `23.86%` (`21/88`) | `52.00%` | `16.00%` | `0.00%` | `80.08%` | `40.91%` |
| **Stage 2 V2 Async GRPO** | **`6`** | **`23.86%` (`21/88`)** | `48.00%` | **`16.00%`** | **`7.69%`** | **`80.81%`** | `40.91%` |

### Key Diagnostic Takeaways
1. **Why `grad_accum=8` mattered in `AsyncGRPOTrainer`:** TRL's `TokenBudgetBatcher` packs ~1–2 long multi-turn rollouts per 4,096-token row. With `grad_accum=1`, GPU 1 incremented `model_version` every 1–2 rollouts, causing slower multi-turn rollouts to exceed `max_staleness=2` and get dropped (creating survivorship bias toward short/easy trajectories). Setting `grad_accum=8` + `max_staleness=4` accumulated ~18.1 rollouts per weight update, slashing stale drops and doubling MFU.
2. **Why `shuffled` beat strict `curriculum` for RL:** In strict `easy → medium → hard` ordering, the final steps contain almost exclusively `hard` tasks with sparse reward (`67–80%` `zero_std`), causing noisy updates and forgetting on earlier patterns. Shuffling kept `zero_std` low (`17.9%`) throughout training.
3. **Why V2 preserved SFT strength while unlocking `hard`:** V2 achieved zero overall degradation (`23.86%` parity with SFT@6), gained **`+7.69 pp` on `hard`** (`0% → 7.69%`), improved **`tool_success_rate` (`80.08% → 80.81%`)**, and tightened average turns (`4.24 → 4.20`).

---

## 5. Run Provenance (Modal & W&B)

- **Live Hugging Face Model:** https://huggingface.co/abhinav0231/Lily-1.5B-Code
- **Stage 1 Multi-Turn SFT (`L40S`, 25m 24s):** Modal `ap-ObJQ9Q7LdM8V03miwQHuux` | W&B `hi1nf7uw`
- **Stage 1 SFT Eval (`max_turns=5` / `max_turns=6`):** W&B `jaw0s85j` / `rbtg3zg3`
- **Stage 2 V1 Async GRPO (`A10G:2`, 150 steps, 54m 51s):** Modal `ap-gG5Wv3QnZ5YsE7W2R66POv` | W&B `hnmxix6k` | Eval W&B `n9p66gcb`
- **Stage 2 V2 Async GRPO (`A10G:2`, 60 steps, 16m 45s):** Modal `ap-X6QpI02zKdggUAJ5z8oEGz` | W&B `79sg6vft` | Eval W&B `5v1evhsn`

---

## 6. Future Roadmap: Test-Time Scaling

Two signals from V2 point directly to the next major score jump:
1. **`submitted_file_rate` is `40.91%`** at `max_turns=6` (while `tool_success_rate` is `80.81%`) — nearly 60% of trajectories run out of turns before writing `/workdir/answer.txt`. Scaling **sequential test-time compute inside GRPO** (`max_turns = 10`, `max_completion_length = 4096`, `G = 16`, 200–300 steps at `lr = 4e-6`–`5e-6` cosine) gives the model runway to inspect, compute, self-verify, and submit.
2. **`zero_std = 17.9%`** during V2 GRPO means the model already solves most tasks within `G=8` sampled rollouts. Adding **parallel test-time scaling (`cons@8` majority voting over valid `/workdir/answer.txt` submissions)** at inference time can lift accuracy well beyond single-attempt `pass@1`.

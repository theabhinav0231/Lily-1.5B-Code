# Lily-1.5B-Code (`Smoldataenv`)

> **Multi-Turn SFT + 2-GPU Asynchronous Multi-Turn GRPO (RLVR)** for autonomous data-analysis and `bash`/Python tool calling on [`FineEnvs/SmolDataEnvs`](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs).

- **Hugging Face Model (`bf16` standalone):** [`abhinav0231/Lily-1.5B-Code`](https://huggingface.co/abhinav0231/Lily-1.5B-Code)
- **Base Model:** [`abhinav0231/Lily-1.5b-v0.3`](https://huggingface.co/abhinav0231/Lily-1.5b-v0.3) (`Qwen2.5-1.5B`)
- **Full Run & Findings Report:** [`REPORT.md`](./REPORT.md)
- **Upstream Environment & Datasets:** Built on [`FineEnvs/04-smoldataenvs`](https://github.com/adithya-s-k/FineEnvs/tree/main/04-smoldataenvs) ([`FineEnvs/SmolDataEnvs`](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs) & [`FineEnvs/SmolDataEnvs-sft`](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-sft))

---

## Results Summary (`eval_matched`, 88 Verified Tasks, `0` Ungraded)

All multi-turn models were evaluated greedily (`temperature=0.0`, `max_turns=6`) on the exact same train-distribution-matched `eval_matched` split (`25 easy / 50 medium / 13 hard`) using the official `SmolDataEnvs` deterministic `grader.py`:

| Metric | Base Single-Turn (`Lily-1.5b-v0.3`) | Single-Turn GRPO (`04` Baseline) | Stage 1: Multi-Turn SFT (`max_turns=6`) | **Stage 2: Multi-Turn Async GRPO (`Lily-1.5B-Code`, `max_turns=6`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Overall `pass@1`** (88) | `4.55%` (`4/88`) | `6.82%` (`6/88`) | `23.86%` (`21/88`) | **`23.86%` (`21/88`)** (**5.25×** vs. base) |
| **`easy` `pass@1`** (25) | `8.00%` (`2/25`) | `16.00%` (`4/25`) | `52.00%` (`13/25`) | `48.00%` (`12/25`) |
| **`medium` `pass@1`** (50) | `4.00%` (`2/50`) | `4.00%` (`2/50`) | `16.00%` (`8/50`) | **`16.00%` (`8/50`)** (**4.0×** vs. base) |
| **`hard` `pass@1`** (13) | `0.00%` (`0/13`) | `0.00%` (`0/13`) | `0.00%` (`0/13`) | **`7.69%` (`1/13`)** (**+7.69 pp** over SFT) |
| **Execution Success Rate** | `14.77%` | `13.64%` | `80.08%` | **`80.81%`** (**+0.73 pp** over SFT) |
| **`tool_used_rate`** | — | — | `100.0%` | **`100.0%`** |
| **`submitted_file_rate`** | — | — | `40.91%` (`36/88`) | `40.91%` (`36/88`) |
| **`avg_turns` / `avg_tool_calls`** | `1.0` | `1.0` | `4.24` / `3.62` | **`4.20` / `3.58`** |

![Evaluation Comparison](./assets/eval_comparison.png)

### Training Curves (W&B Telemetry — V1 vs. V2 Async GRPO)

![Async GRPO V1 vs V2 Telemetry](./assets/async_grpo_v1_vs_v2.png)

---

## Credit to `SmolDataEnvs` & Improvements Over Original `04-smoldataenvs`

This repository builds directly on the tasks, datasets, and deterministic `grader.py` from [**FineEnvs `04-smoldataenvs`**](https://github.com/adithya-s-k/FineEnvs/tree/main/04-smoldataenvs) by Adithya S. Kolavi and the FineEnvs team.

When reproducing and scaling `04-smoldataenvs` on a 1.5B model (`Lily-1.5b-v0.3`), we identified several structural bottlenecks in the original single-turn reference scripts and built an upgraded multi-turn + 2-GPU async RL pipeline on top of it (while keeping all original single-turn modules intact for side-by-side comparison):

| Area | Original `04-smoldataenvs` Reference | Improvements in This Repo (`Smoldataenv`) |
| :--- | :--- | :--- |
| **Interaction Loop** | **Single-turn blind-schema Python**: model guesses CSV column names without seeing files (`~85%` script crash rate, `4.55–6.82%` `pass@1`). | **Multi-turn `bash` tool calling** aligned 100% with `FineEnvs/SmolDataEnvs-sft` (`ls`, `head`, `python3`, `/workdir/answer.txt`), jumping execution success to **`80.81%`** and `pass@1` to **`23.86%` (5.25×)**. |
| **SFT Loss Masking** | Standard full-sequence or template-dependent loss. | **Exact assistant-only span masking** (`-100` on system, user, and `<tool_response>` stdout) without mutating `tokenizer.chat_template`. |
| **Sandbox Concurrency & Quoting** | Shared `/workdir` and inline shell quoting. | **Per-rollout `/tmp/rollout_<uuid>` isolation** + temp `.sh` script upload so multiline `python3 << 'EOF'` heredocs never break escaping and concurrent rollouts sharing a sandbox have **0 collisions**. |
| **RL Engine & GPU Utilization** | 1-GPU synchronous colocated GRPO (~74% GPU idle waiting on sandboxes). | **2-GPU Async Multi-Turn GRPO** (`TRL 1.19 AsyncGRPOTrainer` + `vLLM 0.19.1` on `A10G:2`) with sub-second HTTP LoRA hot-swapping (`~0.35–0.41s`), prefix-sharing `tree_attention`, and exact `env_mask` (`1`=model, `0`=tool output). |
| **RL Stability & Sample Efficiency** | Constant LR + strict easy→hard curriculum + small effective batch causing stale-drop survivorship bias and late-run forgetting. | **`grad_accum=8` (~18.1 rollouts/step)**, **cosine LR + 5% warmup**, **`order_mode="shuffled"`**, **`max_staleness=4`**, cutting stale drops by 4× and **doubling wall-clock MFU (`8.5% → 17.5%`)**. |
| **Infra Hygiene** | Orphaned sandboxes possible on worker exit; infra failures could bias group baselines. | **Union-recorded Daytona sandbox-ID registry** swept in parent `finally:` (`0` leaked sandboxes) + TRL 1.19 all-`None` unscorable handling on `SandboxUnavailable`. |

---

## Architecture

```mermaid
flowchart TD
    A["Base Model: abhinav0231/Lily-1.5b-v0.3"] --> B["Stage 1: Multi-Turn LoRA SFT (train/train_sft.py)"]
    B1["FineEnvs/SmolDataEnvs-sft (4,398 trajectories)"] --> B
    B --> C["Assistant-Only Masking (-100 on system/user/tool_response)"]
    C --> D["Merge LoRA -> Standalone bf16 SFT Checkpoint"]
    D --> E["Stage 2: 2-GPU Async Multi-Turn GRPO (train/train_mt_async_grpo.py)"]
    E --> F["GPU 0: vLLM 0.19.1 Server (HTTP LoRA Hot-Swap)"]
    E --> G["8x Daytona Sandboxes (Per-Rollout /tmp/rollout_uuid Isolation)"]
    F <--> G
    G --> H["Official SmolDataEnvs grader.py + 5 Multi-Turn Rewards"]
    H --> I["GPU 1: TRL 1.19 AsyncGRPOTrainer (Tree Attention + env_mask)"]
    I -->|LoRA Sync| F
    I --> J["Merge RL LoRA into SFT -> abhinav0231/Lily-1.5B-Code"]
```

---

## Repository Structure

```text
.
├── config.py                     # Centralized env-overridable config (SFT, 1-GPU sync GRPO, 2-GPU async GRPO)
├── env/
│   ├── daytona_runner.py         # Daytona sandbox pool, per-rollout /tmp/rollout_<uuid> isolation, .sh upload
│   ├── mt_prompts.py             # Exact FineEnvs/SmolDataEnvs-sft bash tool schema & Qwen2.5 <tool_call> parser
│   ├── mt_rollout.py             # Lockstep multi-turn rollout engine with exact env_mask tracking
│   ├── prompts.py                # Original single-turn prompt templates (preserved for comparison)
│   └── rollout.py                # Original single-turn rollout runner (preserved for comparison)
├── train/
│   ├── train_sft.py              # Stage 1 Multi-Turn LoRA SFT with exact assistant-only masking + merge
│   ├── train_mt_async_grpo.py    # Stage 2 2-GPU Async Multi-Turn GRPO (TRL 1.19 AsyncGRPOTrainer)
│   ├── train_mt_grpo.py          # Stage 2 1-GPU Sync Multi-Turn GRPO (TRL 1.19 GRPOTrainer + colocated vLLM)
│   ├── mt_rewards.py             # 5 multi-turn verifiable & diagnostic reward functions
│   ├── train_grpo.py             # Original single-turn GRPO trainer (preserved)
│   ├── rewards.py                # Original single-turn reward functions (preserved)
│   └── merge_and_push.py         # Merge LoRA into SFT/base standalone bf16 weights & push to HF Hub
├── eval/
│   ├── eval_mt_pass1.py          # Greedy multi-turn pass@1 evaluator with wave-based sandbox scheduling
│   └── eval_pass1.py             # Original single-turn evaluator (preserved)
├── infra/
│   └── train_modal.py            # Modal serverless launcher (L40S SFT/eval, A10G:2 2-GPU Async GRPO)
├── tests/
│   ├── test_mt_smoke.py          # Offline multi-turn + async slot coalescing tests + --live Daytona test
│   └── test_smoke.py             # Single-turn regression tests
├── assets/                       # W&B training curves & evaluation comparison PNG charts
├── REPORT.md                     # Complete Run Report & Findings Report (SFT, V1 vs V2 Async GRPO, Diagnostics)
├── requirements.txt
└── .env.example
```

---

## Quickstart

### 1. Local Setup & Offline Verification

```bash
cp .env.example .env  # Fill in HF_TOKEN, DAYTONA_API_KEY, WANDB_API_KEY
pip install -r requirements.txt

# Run offline unit tests (prompts, assistant-only masking, env_mask, rewards, async slot coalescing)
python tests/test_mt_smoke.py
python tests/test_smoke.py

# Optional: live 2-sandbox Daytona /workdir isolation test
python tests/test_mt_smoke.py --live
```

### 2. Training & Evaluation on Modal

```bash
# 1. Stage 1: Full Multi-Turn LoRA SFT (1x L40S, ~25 min) -> merged bf16 SFT checkpoint
modal run infra/train_modal.py --mode sft

# 2. Evaluate Stage 1 SFT on eval_matched (88 verified tasks, max_turns=6)
modal run infra/train_modal.py --mode mt-eval --split eval_matched --max-turns 6

# 3. Stage 2: 2-GPU Async Multi-Turn GRPO (A10G:2, ~16.7 min) -> merge into SFT -> push to HF Hub
modal run infra/train_modal.py --mode mt-async-train \
  --max-steps 60 --grad-accum 8 --lr 2e-6 --order-mode shuffled \
  --num-tasks 1024 --batch-size 32 --max-turns 6 --num-sandboxes 8 --max-staleness 4

# 4. Final Multi-Turn Eval on pushed model
modal run infra/train_modal.py --mode mt-eval \
  --model-path abhinav0231/Lily-1.5B-Code --split eval_matched --max-turns 6
```

---

## Citation & Acknowledgments

If you use this codebase or model, please credit the upstream **SmolDataEnvs** environment and datasets:

- **FineEnvs / SmolDataEnvs:** [github.com/adithya-s-k/FineEnvs (`04-smoldataenvs`)](https://github.com/adithya-s-k/FineEnvs/tree/main/04-smoldataenvs)
- **Datasets:** [`FineEnvs/SmolDataEnvs`](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs) and [`FineEnvs/SmolDataEnvs-sft`](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-sft)
- **Model:** [`abhinav0231/Lily-1.5B-Code`](https://huggingface.co/abhinav0231/Lily-1.5B-Code)

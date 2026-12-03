"""
Smoldataenv/infra/train_modal.py

Serverless L40S (48GB, bf16) launcher on Modal for Smoldataenv (SmolDataEnv).
Supports BOTH the original single-turn pipeline and the upgraded Multi-Turn SFT +
Multi-Turn Tool-Calling GRPO pipeline.

Usage (run from `C:/Users/Abhinav/RL env`):
  ── Multi-Turn SFT + GRPO Pipeline (Recommended) ─────────────────────────────
  # 1. End-to-end Modal GPU smoke test (SFT 3-step + merge -> MT-GRPO 3-step -> MT-Eval 2 tasks):
  modal run "Smoldataenv/infra/train_modal.py" --mode mt-smoke

  # 2. Stage 1: Full Multi-Turn LoRA SFT on FineEnvs/SmolDataEnvs-sft + merge -> /vol/.../sft_lily_1.5b:
  modal run "Smoldataenv/infra/train_modal.py" --mode sft

  # 3. Multi-Turn greedy pass@1 eval on eval_matched (88 verified tasks):
  modal run "Smoldataenv/infra/train_modal.py" --mode mt-eval --split eval_matched

  # 4. Stage 2: Full Multi-Turn GRPO from merged SFT -> merge into SFT -> push Lily-1.5B-Code:
  modal run "Smoldataenv/infra/train_modal.py" --mode mt-train

  # 5. Full Multi-Turn Pipeline (SFT -> Eval SFT -> MT-GRPO -> Merge & Push -> Final MT-Eval):
  modal run "Smoldataenv/infra/train_modal.py" --mode mt-full

  ── 2-GPU Async Multi-Turn GRPO (GPU 0: vllm serve | GPU 1: AsyncGRPOTrainer) ─
  # 6. 3-step 2-GPU A10G:2 Async RL smoke test + Daytona leak check:
  modal run "Smoldataenv/infra/train_modal.py" --mode mt-async-smoke

  # 7. Full 2-GPU A10G:2 Async Multi-Turn GRPO (8 sandboxes) -> merge into SFT -> push HF:
  modal run "Smoldataenv/infra/train_modal.py" --mode mt-async-train

  ── Original Single-Turn Modes (kept intact) ─────────────────────────────────
  modal run "Smoldataenv/infra/train_modal.py" --mode eval | eval-compare | trial | train | full
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal
from dotenv import load_dotenv

INFRA_DIR = Path(__file__).resolve().parent
PROJECT_DIR = INFRA_DIR.parent
# Load secrets from workspace .env or Smoldataenv/.env (never hardcode keys!)
load_dotenv(PROJECT_DIR.parent / ".env")
load_dotenv(PROJECT_DIR / ".env")

# ---------------------------------------------------------------------------
# 1. Modal App, Persistent Volume & Container Image
# ---------------------------------------------------------------------------

app = modal.App("smoldataenv-grpo")

# Persistent Modal Volume so checkpoints, merged weights, and eval JSONs survive job exit
checkpoints_vol = modal.Volume.from_name("smoldataenv-checkpoints", create_if_missing=True)
VOL_MOUNT = "/vol/smoldata_outputs"

env_secrets = modal.Secret.from_dict(
    {
        "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
        "DAYTONA_API_KEY": os.environ.get("DAYTONA_API_KEY", ""),
        "WANDB_API_KEY": os.environ.get("WANDB_API_KEY", ""),
        "WANDB_PROJECT": os.environ.get("WANDB_PROJECT", "smoldataenv-lily-1.5b"),
        "WANDB_LOG_MODEL": "false",
    }
)

training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.49.0",
        "trl>=0.16.0",
        "peft>=0.14.0",
        "accelerate>=1.0.0",
        "vllm>=0.8.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.29.0",
        "math-verify",
        "daytona<1",
        "wandb>=0.18.0",
        "python-dotenv>=1.0.0",
    )
    # Required by TRL 1.19 AsyncGRPOTrainer's tree_attention kernel (separate layer keeps base cache!)
    .pip_install("kernels")
    # Copy your entire Smoldataenv project into `/root/smoldataenv`
    .add_local_dir(
        PROJECT_DIR,
        remote_path="/root/smoldataenv",
        ignore=[".venv", "__pycache__", "outputs", ".env", ".vscode"],
    )
)


def _setup_remote_path() -> None:
    if "/root/smoldataenv" not in sys.path:
        sys.path.insert(0, "/root/smoldataenv")


# ---------------------------------------------------------------------------
# 2. Remote L40S (48GB) Functions
# ---------------------------------------------------------------------------

@app.function(
    image=training_image,
    gpu="L40S",
    timeout=60 * 60,  # 1 hour max for eval
    secrets=[env_secrets],
    volumes={VOL_MOUNT: checkpoints_vol},
)
def remote_eval(model_id: str, split: str = "eval", run_tag: str = "") -> dict:
    """Run greedy pass@1 eval on L40S 48GB and persist results to Modal Volume."""
    _setup_remote_path()
    from eval.eval_pass1 import run_eval

    safe_name = model_id.replace("/", "_")
    out_path = f"{VOL_MOUNT}/eval_{safe_name}_{split}.json"
    summary = run_eval(
        model_id=model_id,
        split=split,
        out_path=out_path,
        use_vllm=True,
        log_wandb=True,
        run_tag=run_tag,
    )
    checkpoints_vol.commit()
    return summary


@app.function(
    image=training_image,
    gpu="L40S",
    timeout=6 * 60 * 60,  # 6 hours max for full GRPO + merge/push
    secrets=[env_secrets],
    volumes={VOL_MOUNT: checkpoints_vol},
)
def remote_train_and_merge(
    trial: bool = False,
    max_steps: int = 200,
    num_tasks: int = 512,
    order_mode: str = "curriculum",
    push_to_hub: bool = True,
) -> str:
    """Run GRPO training on L40S 48GB (bf16), then merge LoRA weights and push to HF Hub."""
    _setup_remote_path()
    from config import SmolDataConfig
    from train.merge_and_push import merge_and_push
    from train.train_grpo import train

    cfg = SmolDataConfig(
        output_dir=f"{VOL_MOUNT}/grpo_run" + ("_trial" if trial else ""),
        max_steps=max_steps,
        num_train_tasks=num_tasks,
        order_mode=order_mode,
    )

    # 1. Run GRPO training -> saves final LoRA adapter on the persistent volume
    adapter_dir = train(cfg, trial=trial)
    checkpoints_vol.commit()

    # 2. Merge LoRA into base model & override abhinav0231/Lily-1.5B-Code (skipped in --trial)
    if not trial:
        merged_dir = f"{VOL_MOUNT}/merged_lily_1.5b_code"
        merge_and_push(
            adapter_dir=adapter_dir,
            base_model=cfg.base_model,
            hub_model_id=cfg.hub_model_id,
            merged_out_dir=merged_dir,
            hf_token=cfg.hf_token,
            push=push_to_hub,
        )
        checkpoints_vol.commit()
        return cfg.hub_model_id

    return str(adapter_dir)


# ---------------------------------------------------------------------------
# 2b. Multi-Turn SFT + Multi-Turn GRPO + Multi-Turn Eval Functions (L40S 48GB)
# ---------------------------------------------------------------------------

SFT_VOL_DIR = f"{VOL_MOUNT}/sft_lily_1.5b"
SFT_TRIAL_VOL_DIR = f"{VOL_MOUNT}/sft_lily_1.5b_trial"


@app.function(
    image=training_image,
    gpu="L40S",
    timeout=2 * 60 * 60,  # 2 hours max for Stage 1 SFT + merge
    secrets=[env_secrets],
    volumes={VOL_MOUNT: checkpoints_vol},
)
def remote_sft_and_merge(
    trial: bool = False,
    epochs: float = 1.0,
    max_samples: int = 0,
    max_length: int = 4096,
) -> str:
    """
    Stage 1: Multi-Turn LoRA SFT on `FineEnvs/SmolDataEnvs-sft` (assistant-only
    loss), then merge LoRA into `abhinav0231/Lily-1.5b-v0.3` and persist standalone
    `bf16` weights on the Modal Volume for Stage 2 Multi-Turn GRPO.
    """
    _setup_remote_path()
    from config import SmolDataConfig
    from train.train_sft import train_sft

    suffix = "_trial" if trial else ""
    cfg = SmolDataConfig(
        sft_output_dir=f"{VOL_MOUNT}/sft_lily_1.5b_lora{suffix}",
        sft_merged_dir=f"{VOL_MOUNT}/sft_lily_1.5b{suffix}",
        sft_epochs=epochs,
        sft_max_samples=max_samples,
        sft_max_length=max_length,
    )

    _lora_dir, merged_dir = train_sft(cfg, trial=trial, merge=True)
    checkpoints_vol.commit()
    return str(merged_dir)


@app.function(
    image=training_image,
    gpu="L40S",
    timeout=90 * 60,  # 90 minutes max for multi-turn eval
    secrets=[env_secrets],
    volumes={VOL_MOUNT: checkpoints_vol},
)
def remote_mt_eval(
    model_id: str = SFT_VOL_DIR,
    split: str = "eval_matched",
    num_tasks: int = 0,
    max_turns: int = 6,
    run_tag: str = "",
    log_wandb: bool = True,
) -> dict:
    """Run greedy multi-turn pass@1 eval on L40S 48GB and persist results to Modal Volume."""
    _setup_remote_path()
    checkpoints_vol.reload()
    from eval.eval_mt_pass1 import run_mt_eval

    safe_name = model_id.strip("/").replace("/", "_")
    out_path = f"{VOL_MOUNT}/mt_eval_{safe_name}_{split}_t{max_turns}.json"
    summary = run_mt_eval(
        model_id=model_id,
        split=split,
        num_tasks=num_tasks,
        max_turns=max_turns,
        out_path=out_path,
        log_wandb=log_wandb,
        run_tag=run_tag,
    )
    checkpoints_vol.commit()
    return summary


@app.function(
    image=training_image,
    gpu="L40S",
    timeout=6 * 60 * 60,  # 6 hours max for Stage 2 Multi-Turn GRPO + merge/push
    secrets=[env_secrets],
    volumes={VOL_MOUNT: checkpoints_vol},
)
def remote_mt_grpo_and_merge(
    model_path: str = SFT_VOL_DIR,
    trial: bool = False,
    max_steps: int = 150,
    num_tasks: int = 512,
    batch_size: int = 16,
    max_turns: int = 5,
    order_mode: str = "curriculum",
    push_to_hub: bool = True,
) -> str:
    """
    Stage 2: Multi-Turn Tool-Calling GRPO starting from the merged Stage 1 SFT
    checkpoint (`model_path`), then merge the RL LoRA adapter into `model_path`
    (preserving Stage 1 SFT weights!) and override `abhinav0231/Lily-1.5B-Code`.
    """
    _setup_remote_path()
    checkpoints_vol.reload()
    import torch
    from config import SmolDataConfig
    from train.merge_and_push import merge_and_push
    from train.train_mt_grpo import train_mt_grpo

    suffix = "_trial" if trial else ""
    cfg = SmolDataConfig(
        mt_output_dir=f"{VOL_MOUNT}/mt_grpo_run{suffix}",
        mt_max_steps=max_steps,
        num_train_tasks=num_tasks,
        mt_per_device_batch_size=batch_size,
        mt_max_turns=max_turns,
        order_mode=order_mode,
    )

    adapter_dir = train_mt_grpo(cfg, model_path=model_path, trial=trial)
    checkpoints_vol.commit()

    if not trial:
        torch.cuda.empty_cache()
        merged_dir = f"{VOL_MOUNT}/merged_mt_lily_1.5b_code"
        # CRITICAL: merge RL LoRA into `model_path` (which contains SFT weights),
        # NOT into the raw base model `abhinav0231/Lily-1.5b-v0.3`!
        merge_and_push(
            adapter_dir=adapter_dir,
            base_model=model_path,
            hub_model_id=cfg.hub_model_id,
            merged_out_dir=merged_dir,
            hf_token=cfg.hf_token,
            push=push_to_hub,
        )
        checkpoints_vol.commit()
        return cfg.hub_model_id if push_to_hub else merged_dir

    return str(adapter_dir)


@app.function(
    image=training_image,
    gpu=os.environ.get("ASYNC_MODAL_GPU", "A10G:2"),
    timeout=6 * 60 * 60,  # 6 hours max for 2-GPU Async Multi-Turn GRPO + merge/push
    secrets=[env_secrets],
    volumes={VOL_MOUNT: checkpoints_vol},
)
def remote_mt_async_grpo_and_merge(
    model_path: str = SFT_VOL_DIR,
    trial: bool = False,
    max_steps: int = 60,
    num_tasks: int = 1024,
    batch_size: int = 32,
    grad_accum: int = 8,
    max_turns: int = 6,
    num_sandboxes: int = 8,
    max_staleness: int = 4,
    lr: float = 2e-6,
    order_mode: str = "shuffled",
    push_to_hub: bool = True,
) -> str:
    """
    2-GPU Asynchronous Multi-Turn GRPO in one Modal container (default `A10G:2`):
      - GPU 0 (`CUDA_VISIBLE_DEVICES=0`): Dedicated `vllm serve` with `--enable-lora`
        and `VLLM_SERVER_DEV_MODE=1` + `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` for
        sub-50ms HTTP LoRA hot-swapping.
      - GPU 1 (`CUDA_VISIBLE_DEVICES=1`): Dedicated `SmolDataAsyncGRPOTrainer`
        running packed tree-attention gradient updates from TRL's async rollout queue.
    """
    import subprocess
    import time
    import urllib.request

    _setup_remote_path()
    checkpoints_vol.reload()

    # Fallback to base model if trial checkpoint hasn't been created yet on volume
    if model_path.startswith("/") and not Path(model_path).exists():
        fallback = os.environ.get("BASE_MODEL", "abhinav0231/Lily-1.5b-v0.3")
        print(f"[mt-async-modal] {model_path} not found on volume; falling back to {fallback}", flush=True)
        model_path = fallback

    suffix = "_trial" if trial else ""
    out_dir = f"{VOL_MOUNT}/mt_async_grpo_run{suffix}"
    eff_staleness = 2 if trial else max_staleness
    max_loras = eff_staleness + 2  # Required by TRL `select_adapter_sync`
    port = 8000
    vllm_url = f"http://127.0.0.1:{port}"

    # 1. Start dedicated vLLM inference server on GPU 0
    vllm_env = os.environ.copy()
    vllm_env["CUDA_VISIBLE_DEVICES"] = "0"
    vllm_env["VLLM_SERVER_DEV_MODE"] = "1"
    vllm_env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"

    vllm_cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-lora",
        "--max-lora-rank",
        "16",
        "--max-loras",
        str(max_loras),
        "--logprobs-mode",
        "processed_logprobs",
    ]
    print(f"[mt-async-modal] Starting GPU 0 vLLM server: {' '.join(vllm_cmd)}", flush=True)
    vllm_log = open("/tmp/vllm_server.log", "w", encoding="utf-8")
    vllm_proc = subprocess.Popen(vllm_cmd, env=vllm_env, stdout=vllm_log, stderr=subprocess.STDOUT)

    try:
        # 2. Wait for GPU 0 vLLM server `/health` == 200
        t0 = time.time()
        ready = False
        while time.time() - t0 < 300:
            if vllm_proc.poll() is not None:
                vllm_log.flush()
                tail = Path("/tmp/vllm_server.log").read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(
                    f"vLLM server exited early with code {vllm_proc.returncode}:\n{tail}"
                )
            try:
                with urllib.request.urlopen(f"{vllm_url}/health", timeout=3) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2.0)

        if not ready:
            tail = Path("/tmp/vllm_server.log").read_text(encoding="utf-8", errors="replace")[-3000:]
            raise TimeoutError(f"vLLM server did not become ready within 300s:\n{tail}")
        print(f"[mt-async-modal] GPU 0 vLLM server ready in {time.time() - t0:.1f}s!", flush=True)

        # 3. Launch GPU 1 AsyncGRPOTrainer subprocess
        trainer_env = os.environ.copy()
        trainer_env["CUDA_VISIBLE_DEVICES"] = "1"
        trainer_env["PYTHONPATH"] = "/root/smoldataenv"

        trainer_cmd = [
            sys.executable,
            "/root/smoldataenv/train/train_mt_async_grpo.py",
            "--model",
            model_path,
            "--vllm-url",
            vllm_url,
            "--output-dir",
            out_dir,
            "--max-steps",
            str(max_steps),
            "--num-tasks",
            str(num_tasks),
            "--batch-size",
            str(batch_size),
            "--grad-accum",
            str(grad_accum),
            "--max-turns",
            str(max_turns),
            "--num-sandboxes",
            str(num_sandboxes),
            "--max-staleness",
            str(eff_staleness),
            "--lr",
            str(lr),
            "--order-mode",
            order_mode,
        ]
        if trial:
            trainer_cmd.append("--trial")

        print(f"[mt-async-modal] Launching GPU 1 AsyncGRPOTrainer: {' '.join(trainer_cmd)}", flush=True)
        res = subprocess.run(trainer_cmd, env=trainer_env)
        if res.returncode != 0:
            tail = Path("/tmp/vllm_server.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(
                f"AsyncGRPOTrainer exited with code {res.returncode}.\n"
                f"--- Last 2000 chars of /tmp/vllm_server.log ---\n{tail}"
            )
    finally:
        print("[mt-async-modal] Shutting down GPU 0 vLLM server...", flush=True)
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
            vllm_proc.wait(timeout=5)
        vllm_log.close()

    checkpoints_vol.commit()
    adapter_dir = Path(out_dir) / "final_lora"

    # 4. Merge Stage 2 Async GRPO LoRA into `model_path` (preserving Stage 1 SFT weights!)
    if not trial:
        from config import DEFAULT_CONFIG
        from train.merge_and_push import merge_and_push

        merged_dir = f"{VOL_MOUNT}/merged_mt_async_lily_1.5b_code"
        merge_and_push(
            adapter_dir=adapter_dir,
            base_model=model_path,
            hub_model_id=DEFAULT_CONFIG.hub_model_id,
            merged_out_dir=merged_dir,
            hf_token=DEFAULT_CONFIG.hf_token,
            push=push_to_hub,
        )
        checkpoints_vol.commit()
        return DEFAULT_CONFIG.hub_model_id if push_to_hub else merged_dir

    return str(adapter_dir)


@app.function(
    image=training_image,
    timeout=120,
    secrets=[env_secrets],
)
def remote_verify_daytona_clean() -> int:
    """Verify zero active Daytona sandboxes remain (no leaked 3 GiB containers)."""
    from daytona import Daytona, DaytonaConfig

    client = Daytona(DaytonaConfig(api_key=os.environ.get("DAYTONA_API_KEY", "")))
    active = list(client.list())
    print(f"[daytona-check] Remaining sandboxes: {len(active)}", flush=True)
    return len(active)


# ---------------------------------------------------------------------------
# 3. Local CLI Entrypoint (`modal run Smoldataenv/infra/train_modal.py ...`)
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    mode: str = "trial",
    max_steps: int = 60,
    num_tasks: int = 1024,
    batch_size: int = 32,
    grad_accum: int = 8,
    max_turns: int = 6,
    num_sandboxes: int = 8,
    max_staleness: int = 4,
    lr: float = 2e-6,
    order_mode: str = "shuffled",
    split: str = "eval_matched",
    model_path: str = "",
    sft_epochs: float = 1.0,
    sft_max_samples: int = 0,
    no_push: bool = False,
):
    """
    Multi-Turn Modes (1-GPU Sync + 2-GPU Async):
      - mt-async-smoke : 3-step 2-GPU (A10G:2) Async GRPO smoke test + Daytona leak check
      - mt-async-train : Full 2-GPU (A10G:2) Async GRPO (8 sandboxes) -> merge into SFT -> push HF
      - mt-smoke       : End-to-end 1-GPU L40S smoke test (SFT -> MT-GRPO -> MT-Eval -> leak check)
      - sft-trial      : 3-step Stage 1 SFT smoke test + merge
      - sft            : Full Stage 1 Multi-Turn SFT + merge -> /vol/smoldata_outputs/sft_lily_1.5b
      - mt-trial       : 3-step Stage 2 1-GPU Multi-Turn GRPO smoke test (no HF push)
      - mt-train       : Full Stage 2 1-GPU Multi-Turn GRPO -> merge into SFT -> push HF
      - mt-eval        : Multi-Turn greedy pass@1 eval (defaults to SFT checkpoint on eval_matched)
      - mt-full        : Stage 1 SFT -> MT-Eval SFT -> Stage 2 MT-GRPO -> Merge & Push -> Final MT-Eval

    Single-Turn Modes (preserved):
      - eval | eval-compare | trial | train | full
    """
    base_model = os.environ.get("BASE_MODEL", "abhinav0231/Lily-1.5b-v0.3")
    hub_model = os.environ.get("HUB_MODEL_ID", "abhinav0231/Lily-1.5B-Code")

    # ── 2-GPU Async Multi-Turn Modes ─────────────────────────────────────────
    if mode == "mt-async-smoke":
        start = model_path or SFT_TRIAL_VOL_DIR
        print(f"=== [ASYNC SMOKE 1/2] 2-GPU Async Multi-Turn GRPO Trial (start={start}) ===")
        adapter = remote_mt_async_grpo_and_merge.remote(
            model_path=start,
            trial=True,
            order_mode=order_mode,
            push_to_hub=False,
        )
        print("[async-smoke] Adapter saved ->", adapter)

        print("\n=== [ASYNC SMOKE 2/2] Daytona Sandbox Leak Verification ===")
        leaked = remote_verify_daytona_clean.remote()
        assert leaked == 0, f"Leaked {leaked} Daytona sandboxes!"
        print("[async-smoke] 2-GPU ASYNC RL SMOKE TEST PASSED! (0 leaked Daytona sandboxes)")

    elif mode == "mt-async-train":
        start = model_path or SFT_VOL_DIR
        out = remote_mt_async_grpo_and_merge.remote(
            model_path=start,
            trial=False,
            max_steps=max_steps,
            num_tasks=num_tasks,
            batch_size=batch_size,
            grad_accum=grad_accum,
            max_turns=max_turns,
            num_sandboxes=num_sandboxes,
            max_staleness=max_staleness,
            lr=lr,
            order_mode=order_mode,
            push_to_hub=not no_push,
        )
        print("[local] 2-GPU Async MT-GRPO & Merge/Push completed! Model:", out)

    # ── 1-GPU Multi-Turn Modes ───────────────────────────────────────────────
    elif mode == "mt-smoke":
        print("=== [SMOKE 1/4] Stage 1 Multi-Turn SFT Trial (3 steps + merge) ===")
        sft_trial_dir = remote_sft_and_merge.remote(trial=True)
        print("[smoke] SFT trial merged ->", sft_trial_dir)

        print("\n=== [SMOKE 2/4] Stage 2 Multi-Turn GRPO Trial (3 steps, colocated vLLM + Daytona) ===")
        grpo_adapter = remote_mt_grpo_and_merge.remote(
            model_path=sft_trial_dir,
            trial=True,
            order_mode=order_mode,
            push_to_hub=False,
        )
        print("[smoke] MT-GRPO trial adapter ->", grpo_adapter)

        print("\n=== [SMOKE 3/4] Multi-Turn Eval Smoke (2 tasks on eval_matched) ===")
        eval_summary = remote_mt_eval.remote(
            model_id=sft_trial_dir,
            split="eval_matched",
            num_tasks=2,
            max_turns=3,
            run_tag="mt-smoke-eval",
            log_wandb=False,
        )
        print("[smoke] MT-Eval summary:", eval_summary)

        print("\n=== [SMOKE 4/4] Daytona Sandbox Leak Verification ===")
        leaked = remote_verify_daytona_clean.remote()
        assert leaked == 0, f"Leaked {leaked} Daytona sandboxes!"
        print("[smoke] ALL 4 MODAL SMOKE CHECKS PASSED! (0 leaked Daytona sandboxes)")

    elif mode == "sft-trial":
        out = remote_sft_and_merge.remote(trial=True)
        print("[local] SFT trial merged at:", out)

    elif mode == "sft":
        out = remote_sft_and_merge.remote(
            trial=False,
            epochs=sft_epochs,
            max_samples=sft_max_samples,
        )
        print("[local] Stage 1 SFT completed & merged at:", out)

    elif mode == "mt-trial":
        start = model_path or SFT_VOL_DIR
        out = remote_mt_grpo_and_merge.remote(
            model_path=start,
            trial=True,
            order_mode=order_mode,
            push_to_hub=False,
        )
        print("[local] MT-GRPO trial completed! Adapter saved at:", out)

    elif mode == "mt-train":
        start = model_path or SFT_VOL_DIR
        out = remote_mt_grpo_and_merge.remote(
            model_path=start,
            trial=False,
            max_steps=max_steps,
            num_tasks=num_tasks,
            batch_size=batch_size,
            max_turns=max_turns,
            order_mode=order_mode,
            push_to_hub=not no_push,
        )
        print("[local] Stage 2 MT-GRPO & Merge/Push completed! Model:", out)

    elif mode == "mt-eval":
        target = model_path or SFT_VOL_DIR
        tag = f"mt-eval-{Path(target).name.lower()}-{split}"
        summary = remote_mt_eval.remote(
            model_id=target,
            split=split,
            num_tasks=0,
            max_turns=max_turns,
            run_tag=tag,
        )
        print("[local] Multi-Turn Eval Summary:", summary)

    elif mode == "mt-full":
        print("=== [1/4] Stage 1: Multi-Turn LoRA SFT + Merge ===")
        sft_dir = remote_sft_and_merge.remote(
            trial=False,
            epochs=sft_epochs,
            max_samples=sft_max_samples,
        )
        print("Merged SFT checkpoint:", sft_dir)

        print(f"\n=== [2/4] Multi-Turn Eval on SFT Checkpoint ({split}) ===")
        sft_eval = remote_mt_eval.remote(
            model_id=sft_dir,
            split=split,
            max_turns=max_turns,
            run_tag=f"mt-eval-sft-{split}",
        )
        print("SFT Multi-Turn Eval:", sft_eval)

        print("\n=== [3/4] Stage 2: Multi-Turn GRPO + Merge into SFT + Push ===")
        final_model = remote_mt_grpo_and_merge.remote(
            model_path=sft_dir,
            trial=False,
            max_steps=max_steps,
            num_tasks=num_tasks,
            batch_size=batch_size,
            max_turns=max_turns,
            order_mode=order_mode,
            push_to_hub=not no_push,
        )
        print("Final Multi-Turn Model:", final_model)

        print(f"\n=== [4/4] Final Multi-Turn Eval ({split}) ===")
        final_eval = remote_mt_eval.remote(
            model_id=final_model,
            split=split,
            max_turns=max_turns,
            run_tag=f"mt-eval-sft-grpo-{split}",
        )
        print("Final Multi-Turn Eval:", final_eval)
        print(f"\nMulti-Turn Improvement: SFT {sft_eval.get('pass@1')} -> SFT+GRPO {final_eval.get('pass@1')}")

    # ── Single-Turn Modes (preserved) ────────────────────────────────────────
    elif mode == "eval":
        tag = f"eval-{base_model.split('/')[-1].lower()}-{split}"
        summary = remote_eval.remote(model_id=base_model, split=split, run_tag=tag)
        print("[local] Eval Summary:", summary)

    elif mode == "eval-compare":
        print(f"[local] Spawning 2 parallel L40S evals on split={split!r}:")
        print(f"  1) Base   : {base_model}")
        print(f"  2) Trained: {hub_model}")
        base_call = remote_eval.spawn(
            model_id=base_model,
            split=split,
            run_tag=f"eval-base-{split}",
        )
        trained_call = remote_eval.spawn(
            model_id=hub_model,
            split=split,
            run_tag=f"eval-trained-{split}",
        )
        base_summary = base_call.get()
        trained_summary = trained_call.get()
        print("\n=== BASE MODEL EVAL ===")
        print(base_summary)
        print("\n=== TRAINED MODEL EVAL ===")
        print(trained_summary)

    elif mode == "trial":
        out = remote_train_and_merge.remote(trial=True, order_mode=order_mode, push_to_hub=False)
        print("[local] Trial completed! Adapter saved at:", out)

    elif mode == "train":
        out = remote_train_and_merge.remote(
            trial=False,
            max_steps=max_steps,
            num_tasks=num_tasks,
            order_mode=order_mode,
            push_to_hub=not no_push,
        )
        print("[local] Training & Merge/Push completed! Model:", out)

    elif mode == "full":
        print("=== [1/3] Running Baseline Eval (before GRPO) ===")
        before = remote_eval.remote(model_id=base_model, split=split, run_tag="before-grpo-lily-1.5b")
        print("Before GRPO:", before)

        print("\n=== [2/3] Running GRPO Training + LoRA Merge & Push ===")
        remote_train_and_merge.remote(
            trial=False,
            max_steps=max_steps,
            num_tasks=num_tasks,
            order_mode=order_mode,
            push_to_hub=not no_push,
        )

        if not no_push:
            print("\n=== [3/3] Running Post-GRPO Eval (after merge & push) ===")
            after = remote_eval.remote(model_id=hub_model, split=split, run_tag="after-grpo-lily-1.5b-code")
            print("After GRPO:", after)
            print(f"\nImprovement: {before.get('pass@1')} -> {after.get('pass@1')}")
    else:
        raise ValueError(
            f"Unknown mode={mode!r}. Use: mt-smoke | sft-trial | sft | mt-trial | mt-train | "
            f"mt-eval | mt-full | eval | eval-compare | trial | train | full"
        )

"""
Smoldataenv/train/train_mt_grpo.py

Stage 2: Multi-Turn Tool-Calling GRPO on `FineEnvs/SmolDataEnvs` using:
  - Starting checkpoint: merged Stage 1 SFT model (`/vol/smoldata_outputs/sft_lily_1.5b`)
    with a fresh LoRA adapter (r=16, alpha=32) for RL
  - TRL 1.19 `GRPOTrainer` with custom `rollout_func(prompts, trainer)`
  - Colocated vLLM (`vllm_mode="colocate"`) for fast batched multi-turn sampling
  - Exact per-token `env_mask` (`1` = model tokens, `0` = bash tool outputs)
    so policy loss and vLLM IS-ratio never backpropagate into sandbox stdout
  - `DaytonaSandboxPool` with per-rollout `/tmp/rollout_<uuid>` isolation
  - 5 multi-turn reward functions (`train/mt_rewards.py`)

Usage:
    # Quick 3-step GPU smoke test:
    python train/train_mt_grpo.py --trial --model abhinav0231/Lily-1.5b-v0.3

    # Full Stage 2 Multi-Turn GRPO starting from merged SFT checkpoint:
    python train/train_mt_grpo.py --model /vol/smoldata_outputs/sft_lily_1.5b
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG, SmolDataConfig
from env.data_loader import load_smoldata_split
from env.daytona_runner import DaytonaSandboxPool
from env.mt_prompts import build_mt_prompt, prompt_lookup_key
from env.mt_rollout import run_mt_episodes
from train.mt_rewards import build_mt_reward_funcs


def make_mt_rollout_func(
    pool: DaytonaSandboxPool,
    prompt_to_prefix: dict[str, str],
    cfg: SmolDataConfig,
    max_turns: int,
    max_tokens_per_turn: int,
    max_completion_length: int,
):
    """
    Build the TRL 1.19 `rollout_func(prompts, trainer)` closure for multi-turn GRPO.

    How it works on every GRPO step:
      1. TRL has ALREADY synced the latest LoRA weights into `trainer.vllm_generation.llm`.
      2. We map each prompt in `prompts` back to its `bucket_prefix` via `prompt_to_prefix`.
      3. We run up to `max_turns` lockstep (vLLM generate -> Daytona bash exec) rounds
         via `run_mt_episodes(...)`.
      4. We return `prompt_ids`, `completion_ids`, `logprobs`, `env_mask`, plus all
         `mt_*` extra fields (which TRL forwards to `build_mt_reward_funcs()`).
    """
    from trl.generation.vllm_generation import extract_logprobs
    from vllm import SamplingParams

    step_counter = {"n": 0}

    def rollout_func(prompts: list[Any], trainer) -> dict[str, Any]:
        t0 = time.time()
        step_counter["n"] += 1

        bucket_prefixes: list[str] = []
        for p in prompts:
            key = prompt_lookup_key(p)
            if key not in prompt_to_prefix:
                raise KeyError(
                    "Prompt passed to `rollout_func` not found in `prompt_to_prefix` lookup table."
                )
            bucket_prefixes.append(prompt_to_prefix[key])

        vllm_gen = trainer.vllm_generation
        woke_kv = False
        if vllm_gen.mode == "colocate" and getattr(vllm_gen, "enable_sleep_mode", False):
            if getattr(vllm_gen, "_llm_weights_sleeping", False):
                vllm_gen.sync_weights()
            vllm_gen.llm.wake_up(tags=["kv_cache"])
            woke_kv = True

        def _generate_turn(
            active_token_id_lists: list[list[int]],
            turn_max_tokens: int,
        ) -> tuple[list[list[int]], list[list[float | None]]]:
            sp = SamplingParams(
                n=1,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                repetition_penalty=cfg.repetition_penalty,
                max_tokens=turn_max_tokens,
                logprobs=0,
            )
            vllm_inputs = [{"prompt_token_ids": ids} for ids in active_token_id_lists]
            outputs = vllm_gen.llm.generate(vllm_inputs, sampling_params=sp, use_tqdm=False)

            gen_ids = [list(out.outputs[0].token_ids) for out in outputs]
            all_lps, _ = extract_logprobs(outputs)
            # extract_logprobs returns top-k lists per token; index 0 is the sampled token logprob
            gen_lps = [[lp[0] for lp in seq] for seq in all_lps]
            return gen_ids, gen_lps

        try:
            rollout_out = run_mt_episodes(
                prompts=prompts,
                bucket_prefixes=bucket_prefixes,
                tokenizer=trainer.processing_class,
                pool=pool,
                generate_fn=_generate_turn,
                max_turns=max_turns,
                max_tokens_per_turn=max_tokens_per_turn,
                max_completion_length=max_completion_length,
                max_tool_output_chars=cfg.mt_max_tool_output_chars,
                record_transcripts=False,
            )
        finally:
            if woke_kv:
                vllm_gen.llm.sleep(level=2)
                vllm_gen._llm_weights_sleeping = True

        dt = time.time() - t0
        n_rollouts = len(prompts)
        avg_turns = sum(rollout_out["mt_turns"]) / max(1, n_rollouts)
        avg_calls = sum(rollout_out["mt_tool_calls"]) / max(1, n_rollouts)
        sub_rate = sum(1 for x in rollout_out["mt_submitted_file"] if x) / max(1, n_rollouts)
        sbx_fails = sum(1 for x in rollout_out["mt_sandbox_failed"] if x)
        print(
            f"[mt-rollout step={step_counter['n']}] n={n_rollouts} dt={dt:.1f}s "
            f"avg_turns={avg_turns:.2f} avg_bash_calls={avg_calls:.2f} "
            f"submitted={sub_rate:.1%} sbx_fails={sbx_fails}",
            flush=True,
        )
        return rollout_out

    return rollout_func


def train_mt_grpo(
    cfg: SmolDataConfig,
    model_path: str | None = None,
    trial: bool = False,
) -> Path:
    """
    Run Stage 2 Multi-Turn GRPO with LoRA and return the saved LoRA adapter path.
    """
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    start_model = model_path or cfg.sft_merged_dir
    max_steps = 3 if trial else cfg.mt_max_steps
    num_tasks = 16 if trial else cfg.num_train_tasks
    num_generations = 4 if trial else cfg.num_generations
    batch_size = 8 if trial else cfg.mt_per_device_batch_size
    max_turns = min(3, cfg.mt_max_turns) if trial else cfg.mt_max_turns
    run_name = f"{cfg.mt_wandb_run_name}-trial" if trial else cfg.mt_wandb_run_name
    use_wandb = bool(cfg.wandb_api_key or os.environ.get("WANDB_API_KEY"))

    os.environ["WANDB_PROJECT"] = cfg.wandb_project
    os.environ.setdefault("WANDB_LOG_MODEL", "false")

    # 1. Load & order training dataset with multi-turn prompt format
    print(f"[mt-grpo] Loading {cfg.dataset_name} ({num_tasks} tasks, mode={cfg.order_mode})...")
    train_ds = load_smoldata_split(
        dataset_name=cfg.dataset_name,
        split="train",
        order_mode=cfg.order_mode,
        difficulty_filter=cfg.difficulty_filter,
        num_tasks=num_tasks,
        seed=cfg.seed,
        prompt_builder=lambda row: build_mt_prompt(row, input_dir=cfg.sandbox_input_dir),
    )

    tiers = list(train_ds["difficulty_tier"])
    print(
        f"[mt-grpo] Loaded {len(train_ds)} tasks "
        f"(easy={tiers.count('easy')}, medium={tiers.count('medium')}, hard={tiers.count('hard')})"
    )

    # Build deterministic prompt -> bucket_prefix map for rollout_func
    prompt_to_prefix: dict[str, str] = {}
    for row in train_ds:
        prompt_to_prefix[prompt_lookup_key(row["prompt"])] = row["bucket_prefix"]

    # 2. Load starting model (merged Stage 1 SFT checkpoint) & tokenizer
    print(f"[mt-grpo] Loading starting model: {start_model}")
    tokenizer = AutoTokenizer.from_pretrained(start_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        start_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    # 3. Fresh LoRA adapter for Stage 2 RL (will be merged into `start_model`, NOT base v0.3!)
    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 4. Validate GRPOConfig BEFORE warming up Daytona sandboxes (prevents leaked containers)
    reward_funcs = build_mt_reward_funcs(max_turns=max_turns)
    if len(cfg.mt_reward_weights) != len(reward_funcs):
        raise ValueError(
            f"mt_reward_weights length ({len(cfg.mt_reward_weights)}) must match "
            f"reward_funcs length ({len(reward_funcs)})."
        )

    grpo_params = inspect.signature(GRPOConfig.__init__).parameters
    grpo_kwargs: dict[str, Any] = dict(
        output_dir=cfg.mt_output_dir,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
        reward_weights=cfg.mt_reward_weights,
        num_generations=num_generations,
        max_completion_length=cfg.mt_max_completion_length,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        repetition_penalty=1.0,  # CRITICAL for TRL 1.19 vLLM importance sampling
        mask_truncated_completions=True,
        max_steps=max_steps,
        learning_rate=cfg.mt_learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1,  # Matches Daytona concurrency without extra accum steps
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        log_completions=True,
        report_to="wandb" if use_wandb else "none",
        run_name=run_name,
        push_to_hub=False,
    )
    if "shuffle_dataset" in grpo_params:
        grpo_kwargs["shuffle_dataset"] = cfg.order_mode != "curriculum"
    if "max_prompt_length" in grpo_params:
        grpo_kwargs["max_prompt_length"] = 2048
    if "vllm_model_impl" in grpo_params:
        pass  # keep TRL default

    training_args = GRPOConfig(**grpo_kwargs)

    # 5. Pre-warm DaytonaSandboxPool inside try/finally so containers NEVER leak
    num_sbx = 2 if trial else min(cfg.num_sandboxes, max(1, batch_size // num_generations))
    pool = DaytonaSandboxPool(
        num_sandboxes=num_sbx,
        workers_per_sandbox=cfg.workers_per_sandbox,
        api_key=cfg.daytona_api_key,
        hf_token=cfg.hf_token,
        image=cfg.daytona_image,
        input_dir=cfg.sandbox_input_dir,
        exec_timeout_sec=cfg.exec_timeout_sec,
        stage_timeout_sec=cfg.stage_timeout_sec,
    )

    final_lora_dir = Path(cfg.mt_output_dir) / "final_lora"
    try:
        print(f"[mt-grpo] Pre-warming {num_sbx} Daytona sandboxes in parallel...")
        pool.warm_up()

        rollout_func = make_mt_rollout_func(
            pool=pool,
            prompt_to_prefix=prompt_to_prefix,
            cfg=cfg,
            max_turns=max_turns,
            max_tokens_per_turn=cfg.mt_max_tokens_per_turn,
            max_completion_length=cfg.mt_max_completion_length,
        )

        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=reward_funcs,
            rollout_func=rollout_func,
            args=training_args,
            train_dataset=train_ds,
            peft_config=peft_config,
        )

        print(
            f"[mt-grpo] Starting Stage 2 Multi-Turn GRPO "
            f"(steps={max_steps}, batch={batch_size}, G={num_generations}, max_turns={max_turns})..."
        )
        trainer.train()

        final_lora_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_lora_dir))
        tokenizer.save_pretrained(str(final_lora_dir))
        print(f"[mt-grpo] Saved Stage 2 GRPO LoRA adapter -> {final_lora_dir}")
    finally:
        print("[mt-grpo] Tearing down Daytona sandbox pool...")
        pool.close()

    return final_lora_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Multi-Turn GRPO on SmolDataEnvs.")
    parser.add_argument("--model", default=None, help="Starting checkpoint (merged SFT dir or HF repo).")
    parser.add_argument("--trial", action="store_true", help="Run a quick 3-step GPU smoke test.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--order-mode", choices=["curriculum", "shuffled"], default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    if args.max_steps is not None:
        cfg.mt_max_steps = args.max_steps
    if args.num_tasks is not None:
        cfg.num_train_tasks = args.num_tasks
    if args.batch_size is not None:
        cfg.mt_per_device_batch_size = args.batch_size
    if args.max_turns is not None:
        cfg.mt_max_turns = args.max_turns
    if args.order_mode is not None:
        cfg.order_mode = args.order_mode
    if args.output_dir is not None:
        cfg.mt_output_dir = args.output_dir

    train_mt_grpo(cfg, model_path=args.model, trial=args.trial)


if __name__ == "__main__":
    main()

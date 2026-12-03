"""
Smoldataenv/train/train_grpo.py

GRPO Reinforcement Learning for `abhinav0231/Lily-1.5b-v0.3` on SmolDataEnvs
using LoRA, colocated vLLM on A100 80GB, DaytonaSandboxPool, and W&B logging.

Usage:
    # 1. Quick 3-step sanity check on GPU before a full run:
    python train/train_grpo.py --trial

    # 2. Full curriculum GRPO run:
    python train/train_grpo.py
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
from pathlib import Path

# Prevents PyTorch CUDA memory fragmentation when sharing the A100 80GB with vLLM
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config import DEFAULT_CONFIG, SmolDataConfig
from env.data_loader import load_smoldata_split
from env.daytona_runner import DaytonaSandboxPool
from env.prompts import build_prompt
from train.rewards import RewardEvaluator


def train(cfg: SmolDataConfig, trial: bool = False) -> Path:
    """
    Run GRPO training with LoRA and return the path to the saved LoRA adapter.
    """
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    # In --trial mode, shrink steps/tasks so GPU + vLLM + Daytona + W&B can be verified in ~2 mins
    max_steps = 3 if trial else cfg.max_steps
    num_tasks = 16 if trial else cfg.num_train_tasks
    run_name = f"{cfg.wandb_run_name}-trial" if trial else cfg.wandb_run_name

    # Configure W&B environment variables before TRL initializes wandb
    os.environ["WANDB_PROJECT"] = cfg.wandb_project
    os.environ.setdefault("WANDB_LOG_MODEL", "false")

    # 1. Load & Order Training Dataset (Curriculum: easy -> medium -> hard)
    print(f"[train] Loading {cfg.dataset_name} ({num_tasks} tasks, mode={cfg.order_mode})...")
    train_ds = load_smoldata_split(
        dataset_name=cfg.dataset_name,
        split="train",
        order_mode=cfg.order_mode,
        difficulty_filter=cfg.difficulty_filter,
        num_tasks=num_tasks,
        seed=cfg.seed,
        prompt_builder=build_prompt,
    )

    tiers = list(train_ds["difficulty_tier"])
    print(
        f"[train] Loaded {len(train_ds)} tasks "
        f"(easy={tiers.count('easy')}, medium={tiers.count('medium')}, hard={tiers.count('hard')})"
    )

    # 2. Load Base Model (bfloat16) & Tokenizer
    print(f"[train] Loading base model: {cfg.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        )

    # 3. Define LoRA adapter (will be merged into the base model before HF push)
    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 4. Configure TRL GRPOConfig BEFORE booting Daytona so config errors never leak sandboxes
    grpo_kwargs = dict(
        output_dir=cfg.output_dir,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
        reward_weights=cfg.reward_weights,
        num_generations=cfg.num_generations,
        max_completion_length=cfg.max_completion_length,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        repetition_penalty=cfg.repetition_penalty,
        mask_truncated_completions=True, # Do not backprop through truncated completions that hit the 1024-token cap
        max_steps=max_steps,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=16 if trial else cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        log_completions=True,
        report_to="wandb",
        run_name=run_name,
        push_to_hub=False, # We merge LoRA weights and push cleanly via train/merge_and_push.py instead
    )

    # Preserve easy -> medium -> hard order in curriculum mode
    if "shuffle_dataset" in inspect.signature(GRPOConfig.__init__).parameters:
        grpo_kwargs["shuffle_dataset"] = cfg.order_mode != "curriculum"

    training_args = GRPOConfig(**grpo_kwargs)

    # 5. Pre-Warm Daytona Sandbox Pool inside try/finally so sandboxes NEVER leak on error
    num_sbx = 2 if trial else cfg.num_sandboxes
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

    final_lora_dir = Path(cfg.output_dir) / "final_lora"
    try:
        print(f"[train] Pre-warming {num_sbx} Daytona sandboxes in parallel...")
        pool.warm_up()
        evaluator = RewardEvaluator(pool)
        reward_funcs = evaluator.build_reward_funcs()

        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=reward_funcs,
            args=training_args,
            train_dataset=train_ds,
            peft_config=peft_config,
        )

        # 6. Train & Save Final LoRA Adapter
        print(f"[train] Starting GRPO training ({max_steps} steps, G={cfg.num_generations})...")
        trainer.train()

        final_lora_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_lora_dir))
        tokenizer.save_pretrained(str(final_lora_dir))
        print(f"[train] Saved final LoRA adapter -> {final_lora_dir}")

    finally:
        print("[train] Tearing down Daytona sandbox pool...")
        pool.close()

    return final_lora_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Traing Lily-1.5B-v0.3 with GRPO on SmolDataEnvs.")
    parser.add_argument("--trial", action="store_true", help="Run a quick 3-step GPU smoke test.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--order-mode", choices=["curriculum", "shuffled"], default=None)
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.num_tasks is not None:
        cfg.num_tasks = args.num_tasks
        cfg.num_train_tasks = args.num_tasks
    if args.order_mode is not None:
        cfg.order_mode = args.order_mode

    train(cfg, trial=args.trial)

if __name__ == "__main__":
    main()

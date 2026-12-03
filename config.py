"""
SmolDataEnv/config.py

Centralized configuration for the entire SmolDataEnv pipeline:
  - Model & Hugging Face Hub target (base -> merged standalone repo)
  - Dataset & curriculum ordering settings
  - LoRA adapter hyperparameters
  - GRPO + colocated vLLM hyperparameters tuned for an A100 80GB GPU
  - Daytona sandbox settings
  - Weights & Biases (W&B) logging settings

Every setting can be overridden via environment variables so you can run
experiments (e.g., shuffled vs curriculum, different LRs) without editing code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Automatically load secrets from SmolDataEnv/.env (or parent workspace .env)
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR.parent / ".env")
load_dotenv(PROJECT_DIR / ".env")


@dataclass
class SmolDataConfig:
    """Single source of truth for all paths, models, and hyperparameters."""

    # ── 1. Model & Hugging Face Hub ──────────────────────────────────────────
    # Your starting base model (Qwen2.5-1.5B family, already fine-tuned)
    base_model: str = os.environ.get("BASE_MODEL", "abhinav0231/Lily-1.5b-v0.3")
    # Target HF repo to OVERRIDE with the full, merged (base + LoRA) weights
    hub_model_id: str = os.environ.get("HUB_MODEL_ID", "abhinav0231/Lily-1.5B-Code")
    # Local directory where LoRA checkpoints and final merged weights are saved
    output_dir: str = os.environ.get("OUTPUT_DIR", "outputs/lily-1.5b-smoldata-grpo")

    # ── 2. Dataset & Curriculum ──────────────────────────────────────────────
    dataset_name: str = os.environ.get("DATASET_NAME", "FineEnvs/SmolDataEnvs")
    # Number of training tasks to use (5000 = full train split; use e.g. 256-1000 for faster runs)
    num_train_tasks: int = int(os.environ.get("NUM_TRAIN_TASKS", "512"))
    # "curriculum" = easy -> medium -> hard (shuffled within each tier)
    # "shuffled"   = completely random order across all selected tiers
    order_mode: str = os.environ.get("ORDER_MODE", "curriculum")
    # Optional comma-separated filter, e.g. "easy" or "easy,medium". Empty = all 3 tiers.
    difficulty_filter: str = os.environ.get("DIFFICULTY_FILTER", "")
    seed: int = int(os.environ.get("SEED", "42"))

    # ── 3. LoRA Configuration (merged into base model before HF push) ────────
    lora_r: int = int(os.environ.get("LORA_R", "16"))
    lora_alpha: int = int(os.environ.get("LORA_ALPHA", "32"))
    lora_dropout: float = float(os.environ.get("LORA_DROPOUT", "0.05"))
    # All attention + MLP linear layers in Qwen2.5 (standard for RL code/reasoning)
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # ── 4. GRPO & Colocated vLLM (Tuned for A100 80GB) ───────────────────────
    # Number of completions sampled per prompt (group size G in GRPO)
    num_generations: int = int(os.environ.get("NUM_GENERATIONS", "8"))
    # Max tokens the model can generate for a single Python solution
    max_completion_length: int = int(os.environ.get("MAX_COMPLETION_LENGTH", "1024"))
    # Max optimizer steps (start small e.g. 100-300, scale up once curves look healthy)
    max_steps: int = int(os.environ.get("MAX_STEPS", "200"))
    # Slightly higher LR than full fine-tune (3e-6) because we are training LoRA adapters
    learning_rate: float = float(os.environ.get("LEARNING_RATE", "5e-6"))
    # Sampling params during GRPO rollouts (diversity within each group of 8 is critical!)
    temperature: float = float(os.environ.get("TEMPERATURE", "0.8"))
    top_p: float = float(os.environ.get("TOP_P", "1.0"))
    # Keep 1.0 during GRPO so vLLM importance-sampling log-probs remain unbiased
    repetition_penalty: float = float(os.environ.get("REPETITION_PENALTY", "1.0"))
    # On A100 80GB with a 1.5B LoRA model, batch=32 completions (4 tasks x 8 generations)
    # with grad_accum=1 matches our 4 Daytona sandboxes x 8 workers = 32 concurrent rollouts!
    per_device_train_batch_size: int = int(os.environ.get("PER_DEVICE_BATCH", "32"))
    gradient_accumulation_steps: int = int(os.environ.get("GRAD_ACCUM", "1"))
    # Fraction of the 80GB A100 VRAM reserved for colocated vLLM (~32GB for 1.5B = super fast)
    vllm_gpu_memory_utilization: float = float(os.environ.get("VLLM_MEM", "0.40"))
    # Reward weights for [reward_correct, reward_format, reward_ran].
    # Default [1.0, 0.0, 0.0] = pure verifiable accuracy; format & ran are logged to W&B only.
    reward_weights: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    save_steps: int = int(os.environ.get("SAVE_STEPS", "50"))
    logging_steps: int = int(os.environ.get("LOGGING_STEPS", "1"))

    # ── 5. Daytona Sandbox Settings ──────────────────────────────────────────
    # Pre-built data-science image containing pandas, numpy, scipy, sklearn,
    # statsmodels, and /opt/pull_bucket.py for staging SmolDataEnvs CSVs.
    daytona_image: str = os.environ.get(
        "DAYTONA_IMAGE", "docker.io/savatar101/env-data-agent-train:base"
    )
    # Directory inside the sandbox where task CSVs are staged (matches prompt instructions)
    sandbox_input_dir: str = os.environ.get("SANDBOX_INPUT_DIR", "/home/user/input")
    # Pre-warmed pool of Daytona sandboxes (4 sandboxes x 8 workers = 32 concurrent rollouts)
    num_sandboxes: int = int(os.environ.get("NUM_SANDBOXES", "4"))
    workers_per_sandbox: int = int(os.environ.get("WORKERS_PER_SANDBOX", "8"))
    # Tight timeout (30s) so one infinite loop doesn't stall the whole A100 batch
    exec_timeout_sec: int = int(os.environ.get("EXEC_TIMEOUT_SEC", "30"))
    # Timeout (seconds) for pulling a task's CSV files from the HF bucket
    stage_timeout_sec: int = int(os.environ.get("STAGE_TIMEOUT_SEC", "120"))

    # ── 6. Weights & Biases (W&B) Logging ────────────────────────────────────
    wandb_project: str = os.environ.get("WANDB_PROJECT", "smoldataenv-lily-1.5b")
    wandb_run_name: str = os.environ.get("WANDB_RUN_NAME", "lily-1.5b-grpo-curriculum")

    # ── 7. Secrets (read from environment / .env) ────────────────────────────
    hf_token: str = field(default_factory=lambda: os.environ.get("HF_TOKEN", ""))
    daytona_api_key: str = field(default_factory=lambda: os.environ.get("DAYTONA_API_KEY", ""))
    wandb_api_key: str = field(default_factory=lambda: os.environ.get("WANDB_API_KEY", ""))

    # ── 8. Stage 1: Multi-Turn SFT Settings (FineEnvs/SmolDataEnvs-sft) ──────
    sft_dataset_name: str = os.environ.get("SFT_DATASET_NAME", "FineEnvs/SmolDataEnvs-sft")
    sft_output_dir: str = os.environ.get("SFT_OUTPUT_DIR", "outputs/sft_lily_1.5b_lora")
    sft_merged_dir: str = os.environ.get("SFT_MERGED_DIR", "outputs/sft_lily_1.5b")
    sft_epochs: float = float(os.environ.get("SFT_EPOCHS", "1.0"))
    sft_learning_rate: float = float(os.environ.get("SFT_LR", "2e-5"))
    sft_per_device_batch_size: int = int(os.environ.get("SFT_PER_DEVICE_BATCH", "2"))
    sft_gradient_accumulation_steps: int = int(os.environ.get("SFT_GRAD_ACCUM", "8"))
    sft_max_length: int = int(os.environ.get("SFT_MAX_LENGTH", "4096"))
    # Cap SFT rows (0 = use full 4,677 verified multi-turn trajectories)
    sft_max_samples: int = int(os.environ.get("SFT_MAX_SAMPLES", "0"))
    sft_save_steps: int = int(os.environ.get("SFT_SAVE_STEPS", "100"))
    sft_wandb_run_name: str = os.environ.get("SFT_WANDB_RUN_NAME", "lily-1.5b-mt-sft")

    # ── 9. Stage 2: Multi-Turn Tool-Calling GRPO Settings ────────────────────
    mt_output_dir: str = os.environ.get("MT_OUTPUT_DIR", "outputs/lily-1.5b-smoldata-mt-grpo")
    mt_max_turns: int = int(os.environ.get("MT_MAX_TURNS", "6"))
    mt_max_tokens_per_turn: int = int(os.environ.get("MT_MAX_TOKENS_PER_TURN", "512"))
    mt_max_completion_length: int = int(os.environ.get("MT_MAX_COMPLETION_LENGTH", "2048"))
    mt_max_tool_output_chars: int = int(os.environ.get("MT_MAX_TOOL_OUTPUT_CHARS", "2500"))
    # Default 16 (2 tasks x 8 gens) keeps peak VRAM comfortable on L40S 48GB with 2048-tok trajectories
    mt_per_device_batch_size: int = int(os.environ.get("MT_PER_DEVICE_BATCH", "16"))
    mt_max_steps: int = int(os.environ.get("MT_MAX_STEPS", "150"))
    mt_learning_rate: float = float(os.environ.get("MT_LEARNING_RATE", "2e-6"))
    # Weights for [reward_correct, reward_submitted_file, reward_tool_used,
    #              reward_tool_success_rate, reward_turn_efficiency]
    # Primary verifiable accuracy (1.0) + tiny 0.05 file-submission nudge (20x smaller than accuracy)
    # to lift submitted_file_rate from ~42% -> 80%+ without reward hacking.
    mt_reward_weights: list[float] = field(
        default_factory=lambda: [
            float(x)
            for x in os.environ.get("MT_REWARD_WEIGHTS", "1.0,0.05,0.0,0.0,0.0").split(",")
        ]
    )
    mt_wandb_run_name: str = os.environ.get("MT_WANDB_RUN_NAME", "lily-1.5b-mt-grpo-curriculum")

    # ── 10. Stage 2 (Async): 2-GPU Multi-Turn Async GRPO Settings ────────────
    async_output_dir: str = os.environ.get("ASYNC_OUTPUT_DIR", "outputs/lily-1.5b-smoldata-mt-async-grpo-v2")
    async_vllm_host: str = os.environ.get("ASYNC_VLLM_HOST", "127.0.0.1")
    async_vllm_port: int = int(os.environ.get("ASYNC_VLLM_PORT", "8000"))
    # GPU 0 is dedicated to vLLM inference (85% VRAM for large prefix-cached KV cache)
    async_vllm_gpu_memory_utilization: float = float(os.environ.get("ASYNC_VLLM_MEM", "0.85"))
    # Max policy version lag allowed between GPU 0 rollouts and GPU 1 optimizer steps.
    # With 8 sandboxes & batch=32 (4 groups/step), max_staleness=4 eliminates stale-rollout survivorship bias.
    async_max_staleness: int = int(os.environ.get("ASYNC_MAX_STALENESS", "4"))
    # Sync updated LoRA adapter to GPU 0 vLLM server every N optimizer steps via HTTP
    async_weight_sync_steps: int = int(os.environ.get("ASYNC_WEIGHT_SYNC_STEPS", "1"))
    # 8 sandboxes x 3 GiB = 24 GiB (leaves 6 GiB headroom under 30 GiB Daytona free-tier cap)
    async_num_sandboxes: int = int(os.environ.get("ASYNC_NUM_SANDBOXES", "8"))
    # Max concurrent in-flight rollouts on GPU 0 + Daytona (8 sandboxes x 8 gens = 64)
    async_max_concurrent_rollouts: int = int(os.environ.get("ASYNC_MAX_CONCURRENT_ROLLOUTS", "64"))
    # Trainer (GPU 1) batch size: 32 trajectories (4 non-zero-std task groups x 8 gens)
    async_per_device_batch_size: int = int(os.environ.get("ASYNC_PER_DEVICE_BATCH", "32"))
    async_score_centering: bool = os.environ.get("ASYNC_SCORE_CENTERING", "true").lower() == "true"
    async_num_sampler_logprobs: int = int(os.environ.get("ASYNC_NUM_SAMPLER_LOGPROBS", "8"))
    async_wandb_run_name: str = os.environ.get("ASYNC_WANDB_RUN_NAME", "lily-1.5b-mt-async-grpo-v2")


# Convenient module-level default instance
DEFAULT_CONFIG = SmolDataConfig()

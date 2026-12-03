"""
SmolDataEnv/env/data_loader.py

Plumbing for loading `FineEnvs/SmolDataEnvs` and its official deterministic grader.

Responsibilities:
  1. Load `train`, `eval`, or `test` splits from Hugging Face.
  2. Filter by difficulty tiers if requested (e.g., "easy" or "easy,medium").
  3. Order tasks either in:
       - "curriculum" mode: easy -> medium -> hard (shuffled *within* each tier
         so the model sees diverse easy tasks first, then medium, then hard).
       - "shuffled" mode: globally shuffled across all tiers.
  4. Apply your `build_prompt` function (from env/prompts.py) and trim extra
     columns so TRL's GRPOTrainer only receives what it needs.
  5. Download and dynamically import `grader.py` from `FineEnvs/SmolDataEnvs`
     so our rewards match the official benchmark 100%.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Callable, Optional

from datasets import Dataset, concatenate_datasets, load_dataset

# Canonical difficulty order for curriculum learning
TIER_ORDER = ("easy", "medium", "hard")

# Columns required by our rollout runner and SmolDataEnvs' official grader.py
REQUIRED_COLUMNS = {
    "prompt",
    "answer",
    "reward_mode",
    "atol",
    "rtol",
    "bucket_prefix",
    "difficulty_tier",
    "task_id",
}


def load_smoldata_split(
    dataset_name: str = "FineEnvs/SmolDataEnvs",
    split: str = "train",
    order_mode: str = "curriculum",
    difficulty_filter: str = "",
    num_tasks: int = 0,
    seed: int = 42,
    prompt_builder: Optional[Callable[[dict], list[dict]]] = None,
) -> Dataset:
    """
    Load and prepare a split of FineEnvs/SmolDataEnvs.

    Args:
        dataset_name: Hugging Face dataset ID.
        split: One of "train" (5,000), "eval" (144), or "test" (250).
        order_mode:
            - "curriculum": orders tiers easy -> medium -> hard (shuffled within each tier).
            - "shuffled": shuffles the entire split uniformly.
            - "original": keeps dataset's default order (useful for eval/test).
        difficulty_filter: Optional comma-separated tiers, e.g. "easy,medium".
        num_tasks: Cap total tasks (0 = keep all). When using "curriculum" with a cap,
            tasks are sampled proportionally across the selected tiers so you still
            experience all tiers in order instead of only seeing `easy`!
        seed: Random seed for reproducible shuffling.
        prompt_builder: Your `build_prompt(row) -> list[dict]` function from env/prompts.py.
            If provided, adds the `"prompt"` column and removes unused columns for GRPO.

    Returns:
        A Hugging Face `Dataset` ready for GRPOTrainer or evaluation.
    """
    if split == "eval_matched":
        # Build a clean, verified held-out eval set matching `train`'s exact difficulty
        # distribution (train: 28.7% easy, 56.9% medium, 14.4% hard) from `eval_verified`
        # + `test_verified` (146 verified tasks: 25 easy, 86 medium, 35 hard -> 25/50/13 = 88).
        ev = load_dataset(dataset_name, split="eval_verified")
        tv = load_dataset(dataset_name, split="test_verified")
        combined = concatenate_datasets([ev, tv])
        target_counts = {"easy": 25, "medium": 50, "hard": 13}
        matched_buckets = []
        for tier in TIER_ORDER:
            tier_ds = combined.filter(lambda row, t=tier: str(row["difficulty_tier"]).lower() == t)
            tier_ds = tier_ds.shuffle(seed=seed)
            take = min(target_counts[tier], len(tier_ds))
            if take > 0:
                matched_buckets.append(tier_ds.select(range(take)))
        ds: Dataset = concatenate_datasets(matched_buckets)
    else:
        ds: Dataset = load_dataset(dataset_name, split=split)

    # 1. Optional difficulty filtering (e.g. DIFFICULTY_FILTER="easy,medium")
    selected_tiers = list(TIER_ORDER)
    if difficulty_filter:
        allowed = {t.strip().lower() for t in difficulty_filter.split(",") if t.strip()}
        selected_tiers = [t for t in TIER_ORDER if t in allowed]
        ds = ds.filter(lambda row: str(row["difficulty_tier"]).lower() in allowed)

    # 2. Apply ordering strategy
    if order_mode == "curriculum":
        # Split by tier, shuffle *within* each tier so tasks aren't grouped by Kaggle
        # dataset, then concatenate in strict easy -> medium -> hard order.
        tier_buckets = []
        total_available = len(ds)

        for tier in selected_tiers:
            tier_ds = ds.filter(lambda row, t=tier: str(row["difficulty_tier"]).lower() == t)
            if len(tier_ds) == 0:
                continue
            tier_ds = tier_ds.shuffle(seed=seed)

            # If num_tasks is set (e.g. 512 out of 5000), take a proportional slice
            # from each tier so the curriculum still progresses easy -> medium -> hard.
            if num_tasks > 0 and num_tasks < total_available:
                proportion = len(tier_ds) / total_available
                take = max(1, round(num_tasks * proportion))
                tier_ds = tier_ds.select(range(min(take, len(tier_ds))))

            tier_buckets.append(tier_ds)

        if tier_buckets:
            ds = concatenate_datasets(tier_buckets)
            # Trim exact count in case rounding added 1-2 extra rows
            if num_tasks > 0 and len(ds) > num_tasks:
                ds = ds.select(range(num_tasks))

    elif order_mode == "shuffled":
        ds = ds.shuffle(seed=seed)
        if num_tasks > 0:
            ds = ds.select(range(min(num_tasks, len(ds))))

    elif order_mode == "original":
        if num_tasks > 0:
            ds = ds.select(range(min(num_tasks, len(ds))))
    else:
        raise ValueError(
            f"Unknown order_mode={order_mode!r}. Expected 'curriculum', 'shuffled', or 'original'."
        )

    # 3. Map your prompt_builder onto every row (if supplied)
    if prompt_builder is not None:
        # load_from_cache_file=False ensures edits to your prompt text in env/prompts.py
        # immediately take effect instead of silently reusing an old Arrow cache!
        ds = ds.map(
            lambda row: {"prompt": prompt_builder(row)},
            load_from_cache_file=False,
        )
        # Keep `hf_bucket` too if the dataset includes it (useful for bucket fallback)
        keep_cols = set(REQUIRED_COLUMNS)
        if "hf_bucket" in ds.column_names:
            keep_cols.add("hf_bucket")
        drop_cols = [c for c in ds.column_names if c not in keep_cols]
        if drop_cols:
            ds = ds.remove_columns(drop_cols)

    return ds


# Module-level cache so we only download & import grader.py once per process
_GRADER_MODULE = None


def load_official_grader(dataset_name: str = "FineEnvs/SmolDataEnvs"):
    """
    Download and import SmolDataEnvs' official `grader.py` from Hugging Face Hub.

    Why import their exact file instead of writing our own regex matcher?
    Because SmolDataEnvs has per-task grading modes (`exact`, `numeric` with
    atol/rtol, `list`, `yes_no`, `symbolic`) and using the exact official grader
    guarantees zero mismatch between training rewards and benchmark scores.
    """
    global _GRADER_MODULE
    if _GRADER_MODULE is None:
        from huggingface_hub import hf_hub_download

        grader_path = hf_hub_download(
            repo_id=dataset_name,
            filename="grader.py",
            repo_type="dataset",
        )
        spec = importlib.util.spec_from_file_location("smoldataenvs_grader", grader_path)
        module = importlib.util.module_from_spec(spec)
        # Register in sys.modules BEFORE exec_module (required by Python dataclasses)
        sys.modules["smoldataenvs_grader"] = module
        spec.loader.exec_module(module)
        _GRADER_MODULE = module

    return _GRADER_MODULE

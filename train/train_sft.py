"""
Smoldataenv/train/train_sft.py

Stage 1: Multi-Turn LoRA SFT on `FineEnvs/SmolDataEnvs-sft` (4,677 verified
multi-turn `bash` tool-calling trajectories) for `abhinav0231/Lily-1.5b-v0.3`.

Why custom assistant-only label masking?
  - Qwen2.5's chat template does NOT contain Jinja `{% generation %}` tags,
    so TRL's `SFTConfig(assistant_only_loss=True)` fails out-of-the-box.
  - Instead, `build_assistant_only_labels()` locates every exact
    `<|im_start|>assistant\n ... <|im_end|>` token span and masks all system,
    tool-schema, user, and `<tool_response>` tokens with `-100`.
  - This guarantees 100% of SFT gradient goes to assistant reasoning,
    `<tool_call>` JSON formatting, and `<|im_end|>` stopping — ZERO loss
    on sandbox stdout — without mutating `tokenizer.chat_template`.

Usage:
    # Quick 3-step GPU smoke test on 32 trajectories:
    python train/train_sft.py --trial

    # Full 1-epoch SFT + merge into standalone bf16 checkpoint:
    python train/train_sft.py --merge
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG, SmolDataConfig


# ---------------------------------------------------------------------------
# 1. Exact Assistant-Only Label Masking for Qwen2.5 Chat Template
# ---------------------------------------------------------------------------

def build_assistant_only_labels(
    input_ids: list[int],
    assistant_header_ids: list[int],
    im_end_id: int,
) -> list[int]:
    """
    Create causal-LM `labels` where ONLY assistant turns (content + `<tool_call>`
    blocks + closing `<|im_end|>`) are unmasked, and system / user / `<tool_response>`
    tokens are masked with `-100`.

    In Qwen2.5's chat template, every assistant message begins with:
      `<|im_start|>assistant\n`  (`assistant_header_ids`)
    and terminates with:
      `<|im_end|>`               (`im_end_id`)
    """
    n = len(input_ids)
    h_len = len(assistant_header_ids)
    labels = [-100] * n

    i = 0
    while i <= n - h_len:
        if input_ids[i : i + h_len] == assistant_header_ids:
            j = i + h_len
            # Find closing <|im_end|> for this assistant turn
            k = j
            while k < n and input_ids[k] != im_end_id:
                k += 1
            # Unmask assistant payload + closing <|im_end|> (if present before truncation)
            end = min(k + 1, n)
            for pos in range(j, end):
                labels[pos] = input_ids[pos]
            i = end
        else:
            i += 1

    return labels


def prepare_sft_dataset(
    tokenizer,
    dataset_name: str = "FineEnvs/SmolDataEnvs-sft",
    max_length: int = 4096,
    max_samples: int = 0,
    seed: int = 42,
):
    """
    Load `FineEnvs/SmolDataEnvs-sft`, render with the tokenizer's native tool
    chat template, filter trajectories longer than `max_length`, and attach
    exact assistant-only `labels`.
    """
    from datasets import Dataset, load_dataset

    raw_ds = load_dataset(dataset_name, split="train")
    raw_ds = raw_ds.shuffle(seed=seed)
    if max_samples > 0:
        # Take extra headroom before length filtering so we hit ~max_samples kept rows
        pool_n = min(len(raw_ds), max(max_samples * 3, max_samples + 32))
        raw_ds = raw_ds.select(range(pool_n))

    assistant_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is None or im_end_id < 0:
        im_end_id = tokenizer.eos_token_id

    kept_input_ids: list[list[int]] = []
    kept_attention_mask: list[list[int]] = []
    kept_labels: list[list[int]] = []

    skipped_too_long = 0
    skipped_no_assistant = 0

    for row in raw_ds:
        tools_obj = row.get("tools")
        if isinstance(tools_obj, str):
            tools_obj = json.loads(tools_obj)

        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tools=tools_obj,
            tokenize=False,
            add_generation_prompt=False,
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)

        if len(ids) > max_length:
            skipped_too_long += 1
            continue

        labels = build_assistant_only_labels(ids, assistant_header_ids, im_end_id)
        if not any(lbl != -100 for lbl in labels):
            skipped_no_assistant += 1
            continue

        kept_input_ids.append(ids)
        kept_attention_mask.append([1] * len(ids))
        kept_labels.append(labels)

        if max_samples > 0 and len(kept_input_ids) >= max_samples:
            break

    if not kept_input_ids:
        raise RuntimeError(
            f"No SFT trajectories survived max_length={max_length} filtering "
            f"(skipped_too_long={skipped_too_long}, skipped_no_assistant={skipped_no_assistant})."
        )

    avg_len = sum(len(x) for x in kept_input_ids) / len(kept_input_ids)
    avg_asst = sum(sum(1 for l in ls if l != -100) for ls in kept_labels) / len(kept_labels)
    print(
        f"[sft] Prepared {len(kept_input_ids)} trajectories "
        f"(skipped_too_long={skipped_too_long}, skipped_no_assistant={skipped_no_assistant}, "
        f"avg_tokens={avg_len:.0f}, avg_assistant_tokens={avg_asst:.0f})"
    )

    return Dataset.from_dict(
        {
            "input_ids": kept_input_ids,
            "attention_mask": kept_attention_mask,
            "labels": kept_labels,
        }
    )


class AssistantOnlyPadCollator:
    """
    Right-pads variable-length tokenized SFT batches:
      - `input_ids` padded with `pad_token_id`
      - `attention_mask` padded with `0`
      - `labels` padded with `-100`
    """

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# 2. Stage 1 SFT Training & Optional Merge
# ---------------------------------------------------------------------------

def train_sft(
    cfg: SmolDataConfig,
    trial: bool = False,
    merge: bool = False,
) -> tuple[Path, Path | None]:
    """
    Run Stage 1 multi-turn LoRA SFT on `FineEnvs/SmolDataEnvs-sft`.
    Returns `(final_lora_dir, merged_dir_or_none)`.
    """
    import inspect
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    max_samples = 32 if trial else cfg.sft_max_samples
    max_steps = 3 if trial else -1
    run_name = f"{cfg.sft_wandb_run_name}-trial" if trial else cfg.sft_wandb_run_name
    use_wandb = bool(cfg.wandb_api_key or os.environ.get("WANDB_API_KEY"))

    os.environ["WANDB_PROJECT"] = cfg.wandb_project
    os.environ.setdefault("WANDB_LOG_MODEL", "false")

    print(f"[sft] Loading tokenizer & base model: {cfg.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = prepare_sft_dataset(
        tokenizer=tokenizer,
        dataset_name=cfg.sft_dataset_name,
        max_length=cfg.sft_max_length,
        max_samples=max_samples,
        seed=cfg.seed,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = dict(
        output_dir=cfg.sft_output_dir,
        num_train_epochs=cfg.sft_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=cfg.sft_per_device_batch_size,
        gradient_accumulation_steps=1 if trial else cfg.sft_gradient_accumulation_steps,
        learning_rate=cfg.sft_learning_rate,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if trial else 10,
        save_steps=cfg.sft_save_steps,
        save_total_limit=2,
        report_to="wandb" if use_wandb else "none",
        run_name=run_name,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=cfg.seed,
    )
    # transformers v5 replaced `warmup_ratio` with fractional `warmup_steps`
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = 0.0 if trial else 0.05
    else:
        ta_kwargs["warmup_steps"] = 0 if trial else 0.05

    training_args = TrainingArguments(**ta_kwargs)

    collator = AssistantOnlyPadCollator(pad_token_id=tokenizer.pad_token_id)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    print(
        f"[sft] Starting Stage 1 SFT (rows={len(train_ds)}, epochs={cfg.sft_epochs}, "
        f"max_steps={max_steps}, lr={cfg.sft_learning_rate}, max_len={cfg.sft_max_length})..."
    )
    trainer.train()

    final_lora_dir = Path(cfg.sft_output_dir) / "final_lora"
    final_lora_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_lora_dir))
    tokenizer.save_pretrained(str(final_lora_dir))
    print(f"[sft] Saved Stage 1 SFT LoRA adapter -> {final_lora_dir}")

    merged_dir: Path | None = None
    if merge:
        # Release training GPU memory before merging cleanly in bfloat16
        del trainer, model
        torch.cuda.empty_cache()

        from train.merge_and_push import merge_and_push

        merged_dir = merge_and_push(
            adapter_dir=final_lora_dir,
            base_model=cfg.base_model,
            hub_model_id=cfg.hub_model_id,
            merged_out_dir=cfg.sft_merged_dir,
            hf_token=cfg.hf_token,
            push=False,
        )
        print(f"[sft] Merged standalone SFT model -> {merged_dir}")

    return final_lora_dir, merged_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Multi-Turn LoRA SFT on SmolDataEnvs-sft.")
    parser.add_argument("--trial", action="store_true", help="3-step smoke test on 32 trajectories.")
    parser.add_argument("--merge", action="store_true", help="Merge LoRA into standalone bf16 checkpoint.")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--merged-dir", default=None)
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    if args.epochs is not None:
        cfg.sft_epochs = args.epochs
    if args.max_samples is not None:
        cfg.sft_max_samples = args.max_samples
    if args.max_length is not None:
        cfg.sft_max_length = args.max_length
    if args.output_dir is not None:
        cfg.sft_output_dir = args.output_dir
    if args.merged_dir is not None:
        cfg.sft_merged_dir = args.merged_dir

    train_sft(cfg, trial=args.trial, merge=args.merge)


if __name__ == "__main__":
    main()

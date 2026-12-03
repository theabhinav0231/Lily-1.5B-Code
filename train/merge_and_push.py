"""
Smoldataenv/train/merge_and_push.py

Merges a trained LoRA adapter into the base model (`abhinav0231/Lily-1.5b-v0.3`),
saves the complete standalone model + tokenizer locally in bfloat16, and pushes
it to Hugging Face Hub — overriding `abhinav0231/Lily-1.5B-Code` with a full,
ready-to-serve model (no PEFT/LoRA adapter required at inference time).

Usage:
    python train/merge_and_push.py --adapter outputs/lily-1.5b-smoldata-grpo/final_lora
    python train/merge_and_push.py --adapter outputs/lily-1.5b-smoldata-grpo/final_lora --no-push
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG


def merge_and_push(
    adapter_dir: str | Path,
    base_model: str = DEFAULT_CONFIG.base_model,
    hub_model_id: str = DEFAULT_CONFIG.hub_model_id,
    merged_out_dir: str | Path = "outputs/merged_model",
    hf_token: str = DEFAULT_CONFIG.hf_token,
    push: bool = True,
) -> Path:
    """
    Load base model + LoRA adapter, fuse weights with `merge_and_unload()`,
    save full standalone safetensors + tokenizer, and push to Hugging Face Hub.
    """
    import torch
    from huggingface_hub import HfApi
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")

    merged_path = Path(merged_out_dir)
    merged_path.mkdir(parents=True, exist_ok=True)

    # 1. Load the base model in full bfloat16 (never merge into 4-bit quantized weights!)
    print(f"[merge] Loading base model in bfloat16: {base_model}")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))

    # 2. Attach trained LoRA adapter and fold W_merged = W_base + (alpha / r) * B @ A
    print(f"[merge] Attaching LoRA adapter from: {adapter_path}")
    peft_model = PeftModel.from_pretrained(base, str(adapter_path))

    print("[merge] Running merge_and_unload() -> producing standalone model weights...")
    merged_model = peft_model.merge_and_unload()

    # 3. Save complete standalone model (safetensors) + tokenizer locally
    print(f"[merge] Saving merged model to: {merged_path}")
    merged_model.save_pretrained(str(merged_path), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_path))

    # 4. Push to Hugging Face Hub, overriding `abhinav0231/Lily-1.5B-Code`
    if push:
        if not hf_token:
            raise ValueError("HF_TOKEN is missing! Set HF_TOKEN (with write access) in .env.")

        print(f"[merge] Uploading complete merged model to https://huggingface.co/{hub_model_id} ...")
        api = HfApi(token=hf_token)
        # Ensure repo exists (no-op if it already exists)
        api.create_repo(repo_id=hub_model_id, repo_type="model", exist_ok=True)

        # `delete_patterns=["*.safetensors", "*.bin", "adapter_*"]` ensures any old
        # sharded weights or stray LoRA adapter files in the previous repo are cleanly
        # replaced by the newly merged standalone model!
        api.upload_folder(
            folder_path=str(merged_path),
            repo_id=hub_model_id,
            repo_type="model",
            commit_message=(
                f"Override with GRPO-trained merged model "
                f"(base={base_model}, env=FineEnvs/SmolDataEnvs)"
            ),
            delete_patterns=["*.safetensors", "*.bin", "adapter_*", "model.safetensors.index.json"],
        )
        print(f"[merge] Done! Live at: https://huggingface.co/{hub_model_id}")
    else:
        print("[merge] --no-push set; skipped Hugging Face Hub upload.")

    return merged_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA weights and push standalone model to HF Hub.")
    parser.add_argument(
        "--adapter",
        default=str(Path(DEFAULT_CONFIG.output_dir) / "final_lora"),
        help="Path to saved LoRA adapter directory.",
    )
    parser.add_argument("--base-model", default=DEFAULT_CONFIG.base_model)
    parser.add_argument("--hub-model-id", default=DEFAULT_CONFIG.hub_model_id)
    parser.add_argument("--merged-out", default="outputs/merged_model")
    parser.add_argument("--no-push", action="store_true", help="Merge locally without pushing to HF Hub.")
    args = parser.parse_args()

    merge_and_push(
        adapter_dir=args.adapter,
        base_model=args.base_model,
        hub_model_id=args.hub_model_id,
        merged_out_dir=args.merged_out,
        push=not args.no_push,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Publish an evaluated SafeTrace LoRA adapter and its model card to Hugging Face."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "model_card" / "MODEL_CARD_TEMPLATE.md"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Extracted LoRA adapter folder containing adapter_config.json.")
    parser.add_argument("--repo-id", required=True, help="Public Hugging Face repo ID, e.g. your-hf-user/safetrace-9b.")
    parser.add_argument("--model-card", type=Path, help="Reviewed final model card to upload; defaults to model_card/MODEL_CARD_TEMPLATE.md.")
    parser.add_argument("--private", action="store_true", help="Create a private repo. Do not use this for final public release.")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) in your shell. Never hard-code or share it.")
    if not args.adapter_dir.exists() or not (args.adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError("--adapter-dir must point directly to a folder containing adapter_config.json.")
    card = args.model_card or TEMPLATE
    if not card.exists():
        raise FileNotFoundError(f"Model card not found: {card}")
    if "Replace this section" in card.read_text(encoding="utf-8"):
        raise RuntimeError("The model card still contains placeholders. Complete it with actual data and evaluation results before publishing.")

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub: pip install -U huggingface_hub") from exc

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    # Upload adapter weights and the completed model card as model repository files.
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(args.adapter_dir),
        ignore_patterns=["*.tmp", "*.log", "__pycache__", ".DS_Store"],
    )
    api.upload_file(
        path_or_fileobj=str(card),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
    )
    visibility = "private" if args.private else "public"
    print(f"Uploaded {visibility} Hugging Face model: https://huggingface.co/{args.repo_id}")
    if args.private:
        print("WARNING: final hackathon submission requires a publicly accessible model link; switch it to public before submitting.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

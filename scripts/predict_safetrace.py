#!/usr/bin/env python3
"""Run deterministic SafeTrace batch predictions with a Hugging Face base model or LoRA adapter."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoTokenizer


OUTPUT_KEYS = [
    "event_code",
    "nature_code",
    "body_part_code",
    "source_code",
    "secondary_source_code",
]


def load_model(model_id: str, adapter: str | None, load_in_4bit: bool):
    # Qwen3.5's text-only class avoids loading its vision tower for this text task.
    try:
        from transformers import Qwen3_5ForCausalLM
        model_cls = Qwen3_5ForCausalLM
    except ImportError:
        from transformers import AutoModelForCausalLM
        model_cls = AutoModelForCausalLM

    kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("4-bit mode requires a recent Transformers build and bitsandbytes.") from exc
        if torch.cuda.is_available():
            capability_major, _ = torch.cuda.get_device_capability()
            compute_dtype = torch.bfloat16 if capability_major >= 8 else torch.float16
        else:
            compute_dtype = torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = "auto"

    base = model_cls.from_pretrained(model_id, **kwargs)
    if adapter:
        base = PeftModel.from_pretrained(base, adapter)
    base.eval()
    return base


def format_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter", help="Path to extracted Adaption LoRA adapter directory. Omit for base model.")
    parser.add_argument("--input", type=Path, required=True, help="SafeTrace JSONL evaluation file.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL containing id and raw prediction.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--load-in-4bit", action="store_true", help="Use bitsandbytes NF4 quantisation to reduce GPU memory.")
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit; 0 means all records.")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    if args.adapter and not Path(args.adapter).exists():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")

    rows = []
    with args.input.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("id") or not row.get("prompt"):
                raise ValueError(f"Input line {line_number} must contain id and prompt.")
            rows.append(row)
            if args.limit and len(rows) >= args.limit:
                break
    if not rows:
        raise RuntimeError("No records found in input JSONL.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    model = load_model(args.base_model, args.adapter, args.load_in_4bit)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = len(rows)
    with args.output.open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows, start=1):
            prompt_text = format_prompt(tokenizer, row["prompt"])
            inputs = tokenizer(prompt_text, return_tensors="pt")
            model_device = model.get_input_embeddings().weight.device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = generated[0, inputs["input_ids"].shape[1]:]
            prediction = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            output.write(json.dumps({"id": row["id"], "prediction": prediction}, ensure_ascii=False) + "\n")
            if index % 25 == 0 or index == total:
                print(f"Predicted {index:,}/{total:,}")

    print(f"Saved predictions: {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

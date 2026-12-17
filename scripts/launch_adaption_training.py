#!/usr/bin/env python3
"""Upload SafeTrace's OIICS code training split to Adaption and launch AutoScientist SFT."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
AUDIT_JSON = ROOT / "data" / "processed" / "data_audit.json"
RUNS_DIR = ROOT / "runs"
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Validate local train file and report row count; no API calls.")
    mode.add_argument("--launch", action="store_true", help="Upload training split and launch AutoScientist SFT; uses credits.")
    mode.add_argument("--resume-run-id", help="Resume waiting for an existing run after a local timeout or interruption.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Base model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument("--max-iterations", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--target-win-rate", type=float, default=0.70)
    args = parser.parse_args()

    if not args.resume_run_id:
        if not TRAIN_CSV.exists() or not AUDIT_JSON.exists():
            print("ERROR: processed files are missing. Run scripts/prepare_oiics_dataset.py first.", file=sys.stderr)
            return 2

        import pandas as pd
        frame = pd.read_csv(TRAIN_CSV, dtype=str)
        if not {"prompt", "completion"}.issubset(frame.columns):
            print(f"ERROR: train CSV must have prompt/completion columns; got {list(frame.columns)}", file=sys.stderr)
            return 3
        required_codes = {"event_code", "nature_code", "body_part_code", "source_code", "secondary_source_code"}
        import re
        for row_index, completion in enumerate(frame["completion"], start=1):
            try:
                target = json.loads(completion)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid completion JSON at training row {row_index}: {exc}") from exc
            if set(target) != required_codes or any(not isinstance(target[key], str) or not re.fullmatch(r"\d+", target[key]) for key in required_codes):
                raise ValueError(f"Training row {row_index} must have exactly five numeric OIICS code string keys: {sorted(required_codes)}")
        if len(frame) < 1000:
            print(f"ERROR: only {len(frame):,} training rows; Adaption's documented SFT minimum is 1,000.", file=sys.stderr)
            return 4
        audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        print(f"SafeTrace training rows: {len(frame):,}")
        print(f"Temporal split: {audit.get('split_boundaries')}")
        print("Target schema: five OIICS numeric code strings (titles are not model targets).")

        if args.dry_run:
            print("DRY RUN ONLY: no credentials checked, no upload, no credits used, no training started.")
            return 0

    if not os.environ.get("ADAPTION_API_KEY"):
        print("ERROR: Set ADAPTION_API_KEY in your shell. Never hard-code it or send it in chat.", file=sys.stderr)
        return 5

    try:
        from adaption import Adaption
    except ImportError:
        print('ERROR: Install the SDK with: pip install "adaption>=0.7.0"', file=sys.stderr)
        return 6

    client = Adaption()
    if args.resume_run_id:
        run_id = args.resume_run_id
        print(f"Resuming wait for existing AutoScientist run {run_id}...")
        run = client.autoscientist.wait_for_completion(run_id)
        results = {
            "run_id": run_id,
            "dataset_id": getattr(run, "dataset_id", None),
            "model": getattr(run, "model", args.model),
            "status": getattr(run, "status", None),
            "best_win_rate": getattr(run, "best_win_rate", None),
            "iterations_completed": getattr(run, "iterations_completed", None),
            "max_iterations": getattr(run, "max_iterations", None),
            "training_method": getattr(run, "training_method", None),
            "download_available": getattr(run, "download_available", None),
            "best_hyperparams": getattr(run, "best_hyperparams", None),
            "error": getattr(run, "error", None),
        }
        dump_json(RUNS_DIR / "training_results.json", results)
        print(json.dumps(results, indent=2, ensure_ascii=False, default=str))
        if results["status"] != "succeeded":
            raise RuntimeError("AutoScientist has not succeeded. See runs/training_results.json and resume later if still running.")
        if not results["download_available"]:
            raise RuntimeError("Training succeeded but no downloadable checkpoint is available yet.")
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        archive = RUNS_DIR / "best-checkpoint.tgz"
        with client.autoscientist.with_streaming_response.download(run_id) as response:
            response.stream_to_file(str(archive))
        print(f"Best checkpoint downloaded to: {archive}")
        return 0

    catalogue = client.autoscientist.list_models()
    models = {getattr(m, "id", None): m for m in getattr(catalogue, "models", [])}
    if args.model not in models:
        print(f"ERROR: {args.model!r} is not in the live Adaption model catalogue.", file=sys.stderr)
        print("Available model IDs:", file=sys.stderr)
        for model_id in sorted(x for x in models if x):
            print(f"  - {model_id}", file=sys.stderr)
        return 7

    model_meta = models[args.model]
    methods = getattr(model_meta, "methods", None)
    if methods and "sft" not in [str(x).lower() for x in methods] and "instruction" not in [str(x).lower() for x in methods]:
        print(f"ERROR: model {args.model} does not advertise SFT/instruction support: {methods}", file=sys.stderr)
        return 8

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print("Uploading train.csv as a raw prompt/completion dataset...")
    dataset = client.datasets.upload_file(
        str(TRAIN_CSV),
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    dataset_id = getattr(dataset, "dataset_id", None) or getattr(dataset, "id", None)
    if not dataset_id:
        raise RuntimeError(f"Upload response did not contain a dataset ID: {dataset!r}")
    dump_json(RUNS_DIR / "dataset_upload.json", {"dataset_id": dataset_id, "model": args.model, "requested_rows": len(frame)})
    print(f"Uploaded dataset: {dataset_id}. Waiting for processing...")

    while True:
        status = client.datasets.get_status(dataset_id)
        state = getattr(status, "status", None)
        row_count = getattr(status, "row_count", None)
        if state == "failed":
            err = getattr(status, "error_data", None)
            dump_json(RUNS_DIR / "dataset_failed.json", {"dataset_id": dataset_id, "status": state, "error": err})
            raise RuntimeError(f"Dataset ingestion failed: {err}")
        if row_count is not None:
            break
        print(f"  ingestion status={state}; row_count not available yet")
        time.sleep(10)

    if row_count < 1000:
        raise RuntimeError(f"Adaption reports only {row_count} effective rows; SFT minimum is 1,000.")
    print(f"Processed rows confirmed: {row_count:,}. Launching AutoScientist SFT...")

    run = client.autoscientist.create(
        dataset_id=dataset_id,
        model=args.model,
        training_method="instruction",
        column_mapping={"prompt": "prompt", "completion": "completion"},
        max_iterations=args.max_iterations,
        target_win_rate=args.target_win_rate,
        idempotency_key="safetrace-osha-oiics-codes-qwen35-9b-sft",
    )
    run_id = getattr(run, "id", None)
    if not run_id:
        raise RuntimeError(f"AutoScientist response did not contain a run ID: {run!r}")
    dump_json(RUNS_DIR / "run.json", {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "model": getattr(run, "model", args.model),
        "status": getattr(run, "status", None),
    })
    print(f"Training run: {run_id}. Waiting for completion...")

    run = client.autoscientist.wait_for_completion(run_id)
    results = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "model": getattr(run, "model", args.model),
        "status": getattr(run, "status", None),
        "best_win_rate": getattr(run, "best_win_rate", None),
        "iterations_completed": getattr(run, "iterations_completed", None),
        "max_iterations": getattr(run, "max_iterations", None),
        "training_method": getattr(run, "training_method", None),
        "download_available": getattr(run, "download_available", None),
        "best_hyperparams": getattr(run, "best_hyperparams", None),
        "error": getattr(run, "error", None),
    }
    dump_json(RUNS_DIR / "training_results.json", results)
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    if results["status"] != "succeeded":
        raise RuntimeError("AutoScientist did not finish successfully. See runs/training_results.json.")
    if not results["download_available"]:
        raise RuntimeError("Training succeeded but no downloadable checkpoint is available yet.")

    archive = RUNS_DIR / "best-checkpoint.tgz"
    with client.autoscientist.with_streaming_response.download(run_id) as response:
        response.stream_to_file(str(archive))
    print(f"Best checkpoint downloaded to: {archive}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(10)

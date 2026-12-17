#!/usr/bin/env python3
"""Compare base and adapted SafeTrace code predictions on the same sealed test set."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, precision_score, recall_score

FIELDS = [
    "event_code",
    "nature_code",
    "body_part_code",
    "source_code",
    "secondary_source_code",
]


def normalize_code(value: Any) -> str:
    return str(value or "").strip()


def parse_json_object(value: Any) -> dict[str, str] | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict) or set(obj.keys()) != set(FIELDS):
        return None
    if any(not isinstance(obj[field], str) or not re.fullmatch(r"\d+", obj[field].strip()) for field in FIELDS):
        return None
    return {field: normalize_code(obj[field]) for field in FIELDS}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return records


def read_predictions(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in read_jsonl(path):
        if "id" not in row or "prediction" not in row:
            raise ValueError(f"Prediction rows in {path} require id and prediction.")
        identifier = str(row["id"])
        if identifier in mapping:
            raise ValueError(f"Duplicate prediction ID {identifier} in {path}.")
        mapping[identifier] = str(row["prediction"])
    return mapping


def load_train_codes(path: Path | None) -> dict[str, set[str]] | None:
    if path is None:
        return None
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"prompt", "completion"}.issubset(frame.columns):
        raise ValueError("Training CSV must contain prompt and completion columns.")
    known = {field: set() for field in FIELDS}
    for row_index, value in enumerate(frame["completion"], start=1):
        try:
            obj = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid training completion JSON at row {row_index}: {exc}") from exc
        if set(obj) != set(FIELDS):
            raise ValueError(f"Training completion row {row_index} has unexpected keys.")
        for field in FIELDS:
            known[field].add(normalize_code(obj[field]))
    return known


def score_predictions(
    gold_rows: list[dict[str, Any]],
    prediction_map: dict[str, str],
    model_name: str,
    train_codes: dict[str, set[str]] | None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, np.ndarray]:
    y_true = {field: [] for field in FIELDS}
    y_pred = {field: [] for field in FIELDS}
    exact: list[bool] = []
    valid_json: list[bool] = []
    per_class: list[dict[str, Any]] = []

    for row in gold_rows:
        identifier = str(row["id"])
        if identifier not in prediction_map:
            raise ValueError(f"{model_name}: missing prediction for ID {identifier}.")
        gold = row.get("ground_truth", {})
        if set(gold) != set(FIELDS):
            raise ValueError(f"Gold record {identifier} has unexpected ground-truth keys.")
        truth = {field: normalize_code(gold[field]) for field in FIELDS}
        parsed = parse_json_object(prediction_map[identifier])
        valid_json.append(parsed is not None)
        if parsed is None:
            predicted = {field: "__invalid_output__" for field in FIELDS}
        else:
            predicted = parsed
        exact.append(all(predicted[field] == truth[field] for field in FIELDS))
        for field in FIELDS:
            y_true[field].append(truth[field])
            y_pred[field].append(predicted[field])

    gold_ids = {str(row["id"]) for row in gold_rows}
    extra_ids = sorted(set(prediction_map) - gold_ids)
    if extra_ids:
        raise ValueError(f"{model_name}: {len(extra_ids)} extra prediction IDs; examples: {extra_ids[:5]}")
    if len(prediction_map) != len(gold_rows):
        raise ValueError(f"{model_name}: prediction count does not match gold count.")

    field_rows: list[dict[str, Any]] = []
    for field in FIELDS:
        true, pred = y_true[field], y_pred[field]
        labels = sorted(set(true) | set(pred))
        known = train_codes[field] if train_codes else None
        unseen_mask = [value not in known for value in true] if known is not None else []
        field_rows.append({
            "model": model_name,
            "field": field,
            "accuracy": float(np.mean(np.asarray(true) == np.asarray(pred))),
            "macro_f1": float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)),
            "micro_f1": float(f1_score(true, pred, labels=labels, average="micro", zero_division=0)),
            "weighted_f1": float(f1_score(true, pred, labels=labels, average="weighted", zero_division=0)),
            "precision_micro": float(precision_score(true, pred, labels=labels, average="micro", zero_division=0)),
            "recall_micro": float(recall_score(true, pred, labels=labels, average="micro", zero_division=0)),
            "support": len(true),
            "unique_gold_codes": len(set(true)),
            "gold_examples_with_code_unseen_in_train": int(sum(unseen_mask)) if known is not None else None,
            "unique_gold_codes_unseen_in_train": int(len(set(v for v in true if v not in known))) if known is not None else None,
        })
        p, r, f, s = precision_recall_fscore_support(true, pred, labels=labels, average=None, zero_division=0)
        for code, pv, rv, fv, sv in zip(labels, p, r, f, s):
            per_class.append({
                "model": model_name, "field": field, "code": code,
                "precision": float(pv), "recall": float(rv), "f1": float(fv), "support": int(sv),
                "seen_in_train": bool(code in known) if known is not None and code != "__invalid_output__" else None,
            })

    summary = {
        "model": model_name,
        "n_examples": len(exact),
        "exact_match_accuracy_all_five_codes": float(np.mean(exact)) if exact else None,
        "strict_json_code_validity_rate": float(np.mean(valid_json)) if valid_json else None,
        "mean_field_macro_f1": float(np.mean([row["macro_f1"] for row in field_rows])) if field_rows else None,
        "mean_field_accuracy": float(np.mean([row["accuracy"] for row in field_rows])) if field_rows else None,
    }
    return summary, pd.DataFrame(field_rows), pd.DataFrame(per_class), np.asarray(exact, dtype=bool)


def paired_bootstrap(base: np.ndarray, adapted: np.ndarray, iterations: int, seed: int) -> dict[str, Any]:
    if len(base) != len(adapted) or len(base) == 0:
        raise ValueError("Paired bootstrap requires the same non-zero number of examples.")
    rng = np.random.default_rng(seed)
    n = len(base)
    differences = np.empty(iterations, dtype=float)
    base_float, adapted_float = base.astype(float), adapted.astype(float)
    for index in range(iterations):
        sample = rng.integers(0, n, size=n)
        differences[index] = adapted_float[sample].mean() - base_float[sample].mean()
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "metric": "exact_match_accuracy_all_five_codes",
        "base": float(base_float.mean()),
        "adapted": float(adapted_float.mean()),
        "adapted_minus_base": float(adapted_float.mean() - base_float.mean()),
        "ci_95_percentile": [float(low), float(high)],
        "iterations": iterations,
        "seed": seed,
        "caveat": "Paired bootstrap quantifies uncertainty on this fixed test sample; it does not remove source-data bias or taxonomy noise.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, help="Optional train.csv to report test codes not seen during training.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()

    gold = read_jsonl(args.gold)
    base_predictions = read_predictions(args.base)
    adapted_predictions = read_predictions(args.adapted)
    train_codes = load_train_codes(args.train_csv)

    base_summary, base_fields, base_classes, base_exact = score_predictions(gold, base_predictions, "base", train_codes)
    adapted_summary, adapted_fields, adapted_classes, adapted_exact = score_predictions(gold, adapted_predictions, "adapted", train_codes)
    fields = pd.concat([base_fields, adapted_fields], ignore_index=True)
    classes = pd.concat([base_classes, adapted_classes], ignore_index=True)
    bootstrap = paired_bootstrap(base_exact, adapted_exact, args.bootstrap_iterations, args.seed)

    summary = {
        "evaluation_set": str(args.gold),
        "n_examples": len(gold),
        "base": base_summary,
        "adapted": adapted_summary,
        "paired_bootstrap": bootstrap,
        "notes": [
            "Both models are scored on the exact same 2025 incident prompts and labels.",
            "Only numeric code strings are valid outputs; titles and extra keys are invalid.",
            "Unseen test codes are reported separately when --train-csv is supplied.",
            "AutoScientist's internal win rate is not substituted for this independent evaluation.",
            "No hierarchical credit is awarded for prefix matches; code-tree distance requires an authoritative OIICS codebook.",
        ],
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    fields.to_csv(args.out / "per_field_metrics.csv", index=False)
    classes.to_csv(args.out / "per_class_metrics.csv", index=False)
    examples = []
    for model_name, exact_flags in (("base", base_exact), ("adapted", adapted_exact)):
        for index, row in enumerate(gold):
            examples.append({"model": model_name, "id": row["id"], "exact_match_all_codes": bool(exact_flags[index])})
    pd.DataFrame(examples).to_csv(args.out / "per_example_exact_match.csv", index=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved evaluation results under: {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

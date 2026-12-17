#!/usr/bin/env python3
"""Prepare OSHA SIR records using a year-aware OIICS v3-compatible code target.

Primary experiment:
  train: 2024-01-01 through 2024-09-30
  dev:   2024-10-01 through 2024-12-31
  test:  2025-01-01 through 2025-12-31

The 2023 SIR records are excluded from this primary experiment because OSHA's
2022-2023 SIR annual report states those reports used OIICS v2.01, whereas
OSHA's 2024 SIR annual report states 2024-reported SIR data used OIICS v3.0.
This script does not silently merge taxonomies or correct labels.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_URL = "https://www.osha.gov/sites/default/files/January2015toDecember2025.zip"

CODE_FIELDS = {
    "event_code": ("Event", "EventTitle"),
    "nature_code": ("Nature", "NatureTitle"),
    "body_part_code": ("Part of Body", "Part of Body Title"),
    "source_code": ("Source", "SourceTitle"),
    "secondary_source_code": ("Secondary Source", "Secondary Source Title"),
}

INSTRUCTION = (
    "You are SafeTrace, a careful workplace incident coding assistant. "
    "Classify the supplied OSHA severe-injury incident narrative using the "
    "OIICS v3.0-compatible code categories represented in the training data. "
    "Use only information supported by the narrative; do not infer intent, blame, "
    "identity, employer, location, diagnosis, or unstated circumstances. "
    "Return exactly one JSON object with these five keys: event_code, nature_code, "
    "body_part_code, source_code, secondary_source_code. Every value must be a "
    "string containing the exact numeric classification code. Do not return titles, "
    "markdown, explanations, confidence scores, or additional keys."
)

LABEL_KEYS = list(CODE_FIELDS.keys())
REQUIRED_COLUMNS = [
    "ID", "EventDate", "Final Narrative",
    "Nature", "NatureTitle", "Part of Body", "Part of Body Title",
    "Event", "EventTitle", "Source", "SourceTitle",
    "Secondary Source", "Secondary Source Title",
]


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def clean_code(value: Any) -> str:
    """Keep codes as strings; never cast to int, so leading zeros are preserved."""
    text = clean_text(value)
    if not text:
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if not re.fullmatch(r"\d+", text):
        raise ValueError(f"Non-numeric OIICS code value encountered: {value!r}")
    return text


def norm_narrative(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def load_source(path: Path | None, url: str) -> tuple[pd.DataFrame, str]:
    if path:
        if not path.exists():
            raise FileNotFoundError(f"Input file does not exist: {path}")
        payload = path.read_bytes()
        source = str(path)
    else:
        import requests
        print(f"Downloading OSHA SIR export: {url}")
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        payload = response.content
        source = url

    def read_csv(raw: bytes) -> pd.DataFrame:
        try:
            return pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False, encoding="cp1252")

    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise RuntimeError("The supplied ZIP contains no CSV file.")
            csv_name = max(csv_names, key=lambda name: archive.getinfo(name).file_size)
            print(f"Reading {csv_name} from {source}")
            return read_csv(archive.read(csv_name)), source
    return read_csv(payload), source


def jsonl_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_prompt(narrative: str) -> str:
    return f"{INSTRUCTION}\n\nIncident narrative:\n{narrative}\n\nJSON output:"


def unique_code_title_map(frame: pd.DataFrame, field: str, code_col: str, title_col: str) -> dict[str, str]:
    pairs = frame[[code_col, title_col]].drop_duplicates()
    conflicts = pairs.groupby(code_col)[title_col].nunique()
    conflicts = conflicts[conflicts > 1]
    if len(conflicts):
        examples = {
            str(code): sorted(pairs.loc[pairs[code_col] == code, title_col].astype(str).unique().tolist())
            for code in conflicts.index[:10]
        }
        raise RuntimeError(
            f"{field}: code-to-title conflicts remain in 2024-2025 data. "
            f"Do not choose titles automatically. Examples: {examples}"
        )
    return {
        str(row[code_col]): str(row[title_col])
        for _, row in pairs.sort_values([code_col, title_col]).drop_duplicates(code_col).iterrows()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="OSHA SIR CSV or ZIP. If omitted, fetch the current official ZIP URL.")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Official OSHA ZIP URL (default: {DEFAULT_URL})")
    parser.add_argument("--min-narrative-chars", type=int, default=40)
    parser.add_argument("--train-start", default="2024-01-01")
    parser.add_argument("--dev-start", default="2024-10-01")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--test-end-exclusive", default="2026-01-01")
    args = parser.parse_args()

    try:
        raw, source = load_source(args.input, args.url)
        missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
        if missing:
            raise KeyError(f"Missing required OSHA columns: {missing}. Available columns: {list(raw.columns)}")

        raw_count = len(raw)
        work = pd.DataFrame()
        work["record_id"] = raw["ID"].map(clean_text)
        work["date"] = pd.to_datetime(raw["EventDate"], errors="coerce")
        work["narrative"] = raw["Final Narrative"].map(clean_text)
        for field, (code_col, title_col) in CODE_FIELDS.items():
            work[field] = raw[code_col].map(clean_code)
            work[field.replace("_code", "_title")] = raw[title_col].map(clean_text)

        invalid_dates = int(work["date"].isna().sum())
        work = work.dropna(subset=["date"]).copy()
        work = work[(work["date"] >= args.train_start) & (work["date"] < args.test_end_exclusive)].copy()
        rows_in_year_window = len(work)

        short_narratives = work["narrative"].str.len() < args.min_narrative_chars
        rows_short_narrative = int(short_narratives.sum())
        work = work[~short_narratives].copy()

        missing_by_field = {field: int(work[field].eq("").sum()) for field in LABEL_KEYS}
        missing_any = work[LABEL_KEYS].eq("").any(axis=1)
        rows_missing_any_code = int(missing_any.sum())
        work = work[~missing_any].copy()

        # Reject conflicting duplicate OSHA IDs; collapse only byte-equivalent
        # records under the same ID. Different IDs with repeated narratives are
        # treated separately only when their labels agree.
        if work["record_id"].eq("").any():
            raise RuntimeError("Some eligible rows have an empty OSHA ID. Refusing to create unstable IDs.")
        id_cols = ["date", "narrative"] + LABEL_KEYS
        duplicate_ids = work[work.duplicated("record_id", keep=False)]
        conflicting_id_set: set[str] = set()
        for record_id, group in duplicate_ids.groupby("record_id"):
            if len(group[id_cols].drop_duplicates()) > 1:
                conflicting_id_set.add(record_id)
        rows_conflicting_ids = int(work["record_id"].isin(conflicting_id_set).sum())
        work = work[~work["record_id"].isin(conflicting_id_set)].copy()
        before_id_dedup = len(work)
        work = work.drop_duplicates("record_id", keep="first").copy()
        rows_exact_duplicate_ids_removed = before_id_dedup - len(work)

        work["narrative_key"] = work["narrative"].map(norm_narrative)
        target_cols = LABEL_KEYS
        duplicated_text = work[work.duplicated("narrative_key", keep=False)]
        conflicting_text_keys: set[str] = set()
        for key, group in duplicated_text.groupby("narrative_key"):
            if len(group[target_cols].drop_duplicates()) > 1:
                conflicting_text_keys.add(key)
        rows_conflicting_narrative_duplicates = int(work["narrative_key"].isin(conflicting_text_keys).sum())
        work = work[~work["narrative_key"].isin(conflicting_text_keys)].copy()
        before_text_dedup = len(work)
        work = work.sort_values(["date", "record_id"]).drop_duplicates("narrative_key", keep="first").copy()
        rows_same_label_narrative_duplicates_removed = before_text_dedup - len(work)

        # Hash the public record ID before it enters prediction/gold artifacts.
        # The raw ID is never copied into prompts, targets, or outputs.
        work["artifact_id"] = work["record_id"].map(
            lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]
        )

        train_start = pd.Timestamp(args.train_start)
        dev_start = pd.Timestamp(args.dev_start)
        test_start = pd.Timestamp(args.test_start)
        test_end = pd.Timestamp(args.test_end_exclusive)
        if not (train_start < dev_start < test_start < test_end):
            raise ValueError("Split boundaries must be ordered: train-start < dev-start < test-start < test-end.")

        train_df = work[(work["date"] >= train_start) & (work["date"] < dev_start)].copy()
        dev_df = work[(work["date"] >= dev_start) & (work["date"] < test_start)].copy()
        test_df = work[(work["date"] >= test_start) & (work["date"] < test_end)].copy()
        if len(train_df) < 1000:
            raise RuntimeError(f"Only {len(train_df):,} training rows remain; at least 1,000 are required by the documented SFT workflow.")
        if not len(dev_df) or not len(test_df):
            raise RuntimeError(f"Empty split detected: train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}")

        # Validate the code-to-title relationship across both the 2024 and 2025
        # periods. One title can legitimately appear for more than one code;
        # the reverse mapping (one code -> multiple titles) is rejected.
        full_codebooks: dict[str, dict[str, str]] = {}
        train_dev_codebooks: dict[str, dict[str, str]] = {}
        for field, (code_col, title_col) in CODE_FIELDS.items():
            full_codebooks[field] = unique_code_title_map(work, field, field, field.replace("_code", "_title"))
            train_dev_frame = pd.concat([train_df, dev_df], ignore_index=True)
            train_dev_codebooks[field] = unique_code_title_map(
                train_dev_frame, field, field, field.replace("_code", "_title")
            )

        train_rows: list[dict[str, str]] = []
        for _, row in train_df.iterrows():
            target = {field: str(row[field]) for field in LABEL_KEYS}
            train_rows.append({"prompt": make_prompt(row["narrative"]), "completion": json.dumps(target, ensure_ascii=False)})

        def build_eval_rows(frame: pd.DataFrame, include_gold: bool) -> list[dict[str, Any]]:
            records = []
            for _, row in frame.iterrows():
                item: dict[str, Any] = {
                    "id": str(row["artifact_id"]),
                    "prompt": make_prompt(row["narrative"]),
                }
                if include_gold:
                    item["ground_truth"] = {field: str(row[field]) for field in LABEL_KEYS}
                records.append(item)
            return records

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(train_rows, columns=["prompt", "completion"]).to_csv(
            PROCESSED_DIR / "train.csv", index=False, encoding="utf-8-sig"
        )
        jsonl_write(PROCESSED_DIR / "dev.jsonl", build_eval_rows(dev_df, include_gold=True))
        jsonl_write(PROCESSED_DIR / "test_prompts.jsonl", build_eval_rows(test_df, include_gold=False))
        test_gold = [
            {"id": str(row["artifact_id"]), "ground_truth": {field: str(row[field]) for field in LABEL_KEYS}}
            for _, row in test_df.iterrows()
        ]
        jsonl_write(PROCESSED_DIR / "test_gold.jsonl", test_gold)

        codebook = {
            "classification_system": "OIICS v3.0-compatible codes; primary experiment uses 2024 training/development and 2025 temporal test records",
            "scope": "Code-to-title mappings observed in 2024 training and development records only; not an authoritative replacement for the BLS manual.",
            "fields": train_dev_codebooks,
        }
        (PROCESSED_DIR / "taxonomy_codebook.json").write_text(
            json.dumps(codebook, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        train_code_sets = {field: set(train_df[field]) for field in LABEL_KEYS}
        unseen_in_test = {
            field: sorted(set(test_df[field]) - train_code_sets[field]) for field in LABEL_KEYS
        }
        source_sha256 = None
        if args.input and args.input.exists():
            source_sha256 = hashlib.sha256(args.input.read_bytes()).hexdigest()
        audit = {
            "source": source,
            "source_sha256": source_sha256,
            "raw_rows": int(raw_count),
            "input_columns_verified": REQUIRED_COLUMNS,
            "classification_scope": {
                "training_and_dev": "2024 records; OSHA's 2024 SIR annual report states v3.0 OIICS codes were used in SIR data reported in 2024.",
                "test": "2025 records; code-to-title mappings checked for internal stability against 2024, but a 2025-specific OSHA annual version statement was not used by this script.",
                "excluded": "2023 records excluded from the primary experiment; OSHA's 2022-2023 SIR annual report states v2.01 codes were used for SIR data in 2022 and 2023.",
            },
            "split_boundaries": {
                "train": f"{args.train_start} through {(dev_start - pd.Timedelta(days=1)).date()}",
                "dev": f"{args.dev_start} through {(test_start - pd.Timedelta(days=1)).date()}",
                "test": f"{args.test_start} through {(test_end - pd.Timedelta(days=1)).date()}",
            },
            "row_counts": {"train": len(train_df), "dev": len(dev_df), "test": len(test_df)},
            "date_ranges": {
                "train": [str(train_df["date"].min().date()), str(train_df["date"].max().date())],
                "dev": [str(dev_df["date"].min().date()), str(dev_df["date"].max().date())],
                "test": [str(test_df["date"].min().date()), str(test_df["date"].max().date())],
            },
            "filters_and_exclusions": {
                "invalid_dates_in_raw": invalid_dates,
                "rows_in_2024_2025_window_before_filters": rows_in_year_window,
                "rows_short_narrative_excluded": rows_short_narrative,
                "missing_code_counts_after_narrative_filter": missing_by_field,
                "rows_missing_any_target_code_excluded": rows_missing_any_code,
                "conflicting_duplicate_ids_excluded": rows_conflicting_ids,
                "exact_duplicate_ids_removed": rows_exact_duplicate_ids_removed,
                "conflicting_exact_narratives_excluded": rows_conflicting_narrative_duplicates,
                "same_label_exact_narrative_duplicates_removed": rows_same_label_narrative_duplicates_removed,
            },
            "code_cardinality": {
                field: {
                    "train_unique_codes": int(train_df[field].nunique()),
                    "dev_unique_codes": int(dev_df[field].nunique()),
                    "test_unique_codes": int(test_df[field].nunique()),
                    "train_dev_code_to_title_dictionary_size": len(train_dev_codebooks[field]),
                    "test_codes_unseen_in_train": len(unseen_in_test[field]),
                    "test_unseen_codes": unseen_in_test[field],
                    "test_title_values_not_used_as_targets": True,
                }
                for field in LABEL_KEYS
            },
            "code_title_validation": {
                "2024_2025_code_to_multiple_titles": {field: 0 for field in LABEL_KEYS},
                "note": "Verified in the loaded rows by unique_code_title_map; title-to-multiple-code mappings are allowed because the model target is the numeric code.",
            },
            "privacy": "Only narrative text and numeric OIICS codes are copied into prompts/targets. OSHA ID is hashed to an opaque artifact join key. Employer, address, site, state, ZIP, geocode and inspection fields are excluded.",
        }
        (PROCESSED_DIR / "data_audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        print("\nSafeTrace OIICS dataset preparation complete.")
        print(f"  Train: {len(train_df):,} -> {PROCESSED_DIR / 'train.csv'}")
        print(f"  Dev:   {len(dev_df):,} -> {PROCESSED_DIR / 'dev.jsonl'}")
        print(f"  Test prompts: {len(test_df):,} -> {PROCESSED_DIR / 'test_prompts.jsonl'}")
        print(f"  Sealed test labels: {len(test_df):,} -> {PROCESSED_DIR / 'test_gold.jsonl'}")
        print(f"  Codebook: {PROCESSED_DIR / 'taxonomy_codebook.json'}")
        print(f"  Audit: {PROCESSED_DIR / 'data_audit.json'}")
        print("IMPORTANT: upload only train.csv to Adaption. Never upload dev.jsonl, test_prompts.jsonl or test_gold.jsonl.")
        print("The 2025 test gold must remain sealed until both base and adapted predictions are saved.")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

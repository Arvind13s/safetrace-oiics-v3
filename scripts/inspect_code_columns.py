#!/usr/bin/env python3
"""
Inspect OSHA SIR OIICS code columns and verify the local export's date coverage.

This script deliberately does NOT print narratives, employer names, addresses,
geocoordinates, inspection identifiers, or other workplace identifiers.
It preserves code values as strings to avoid losing leading zeroes.

Run from the project root:
  python scripts/inspect_code_columns.py --raw data/raw/January2015toDecember2025.csv
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

PAIRS = {
    "Nature": "NatureTitle",
    "Part of Body": "Part of Body Title",
    "Event": "EventTitle",
    "Source": "SourceTitle",
    "Secondary Source": "Secondary Source Title",
}

DATE_COL = "EventDate"


def safe_str(value):
    if pd.isna(value):
        return None
    return str(value).strip()


def inspect_pair(df: pd.DataFrame, code_col: str, title_col: str) -> dict:
    if code_col not in df.columns or title_col not in df.columns:
        return {
            "present": False,
            "missing_columns": [
                c for c in (code_col, title_col) if c not in df.columns
            ],
        }

    code = df[code_col].astype("string").str.strip()
    title = df[title_col].astype("string").str.strip()
    valid = code.notna() & code.ne("") & title.notna() & title.ne("")

    pairs = pd.DataFrame({"code": code[valid], "title": title[valid]})
    code_to_titles = pairs.groupby("code")["title"].nunique()
    title_to_codes = pairs.groupby("title")["code"].nunique()

    # A code string should ordinarily be numeric in this export, but preserve
    # the original representation and report what we observe.
    numeric = pd.to_numeric(code[valid], errors="coerce")
    numeric_rate = float(numeric.notna().mean()) if len(numeric) else None

    examples = (
        pairs.drop_duplicates()
        .sort_values(["code", "title"])
        .head(30)
        .to_dict(orient="records")
    )

    multiple_titles = [
        {"code": str(k), "title_count": int(v)}
        for k, v in code_to_titles[code_to_titles > 1].items()
    ][:100]
    multiple_codes = [
        {"title": str(k), "code_count": int(v)}
        for k, v in title_to_codes[title_to_codes > 1].items()
    ][:100]

    return {
        "present": True,
        "code_column": code_col,
        "title_column": title_col,
        "code_dtype_as_loaded": str(df[code_col].dtype),
        "title_dtype_as_loaded": str(df[title_col].dtype),
        "nonempty_code_title_rows": int(valid.sum()),
        "unique_code_values": int(code[valid].nunique()),
        "unique_title_values": int(title[valid].nunique()),
        "numeric_parse_rate": numeric_rate,
        "codes_mapping_to_multiple_titles_count": int((code_to_titles > 1).sum()),
        "titles_mapping_to_multiple_codes_count": int((title_to_codes > 1).sum()),
        "code_to_multiple_titles_examples": multiple_titles,
        "title_to_multiple_codes_examples": multiple_codes,
        "sample_code_title_pairs": examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="Path to the raw OSHA CSV")
    parser.add_argument(
        "--out",
        default="data/processed/diagnostics/code_column_inspection.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    raw_path = Path(args.raw)
    if not raw_path.exists():
        raise SystemExit(f"Input CSV not found: {raw_path}")

    # Read only fields needed for schema, code/title mapping and date coverage.
    needed = [DATE_COL]
    for code_col, title_col in PAIRS.items():
        needed.extend([code_col, title_col])

    header = pd.read_csv(raw_path, nrows=0, encoding="utf-8-sig")
    available = [c for c in needed if c in header.columns]
    df = pd.read_csv(
        raw_path,
        usecols=available,
        dtype="string",
        low_memory=False,
        encoding="utf-8-sig",
    )

    result = {
        "input_file_name": raw_path.name,
        "input_file_size_bytes": raw_path.stat().st_size,
        "rows_read": int(len(df)),
        "columns_checked": available,
        "code_title_pairs": {},
        "date_coverage": {},
        "interpretation_notes": [
            "Code values are kept as strings to preserve their exact formatting.",
            "A code/title mapping inconsistency is flagged for investigation, not auto-corrected.",
            "No narrative, employer, address, geocode, or inspection fields are emitted.",
        ],
    }

    for code_col, title_col in PAIRS.items():
        result["code_title_pairs"][code_col] = inspect_pair(df, code_col, title_col)

    if DATE_COL in df.columns:
        dates = pd.to_datetime(df[DATE_COL], errors="coerce")
        result["date_coverage"] = {
            "valid_dates": int(dates.notna().sum()),
            "invalid_or_missing_dates": int(dates.isna().sum()),
            "min_date": dates.min().date().isoformat() if dates.notna().any() else None,
            "max_date": dates.max().date().isoformat() if dates.notna().any() else None,
            "rows_after_2025_11_30": int((dates > pd.Timestamp("2025-11-30")).sum()),
            "rows_in_december_2025": int(
                ((dates >= pd.Timestamp("2025-12-01")) &
                 (dates <= pd.Timestamp("2025-12-31"))).sum()
            ),
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Inspection saved to: {out_path}")
    print(f"Rows read: {len(df):,}")
    print("Code-column summary:")
    for code_col, info in result["code_title_pairs"].items():
        if not info.get("present"):
            print(f"  {code_col}: missing expected code/title column(s)")
            continue
        print(
            f"  {code_col}: {info['unique_code_values']:,} codes / "
            f"{info['unique_title_values']:,} titles; "
            f"numeric parse rate={info['numeric_parse_rate']:.3f}"
        )
    print("Date coverage:", json.dumps(result["date_coverage"], ensure_ascii=False))


if __name__ == "__main__":
    main()

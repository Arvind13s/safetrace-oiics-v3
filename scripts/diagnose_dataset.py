#!/usr/bin/env python3
"""Audit SafeTrace prepared splits, taxonomy labels, and raw source schema.

This script reports possible label-title aliases but NEVER merges them.
Always prefer official OIICS codes over title-string normalisation when available.
"""
from __future__ import annotations
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path
from typing import Any
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIELDS = {
    "event_title": "event",
    "nature_title": "nature",
    "part_of_body_title": "body_part",
    "source_title": "source",
    "secondary_source_title": "secondary_source",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out=[]
    with path.open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: out.append(json.loads(line))
                except json.JSONDecodeError as e: raise ValueError(f"Invalid JSON at {path}:{n}: {e}")
    return out


def norm_alias(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).casefold())


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=ROOT/"data"/"raw"/"January2015toDecember2025.csv",
                    help="Original OSHA CSV, used only to inspect column names.")
    args=ap.parse_args()
    train_path=PROC/"train.csv"; dev_path=PROC/"dev.jsonl"; gold_path=PROC/"test_gold.jsonl"
    for p in [train_path,dev_path,gold_path]:
        if not p.exists(): raise FileNotFoundError(f"Missing prepared file: {p}")
    if not args.raw.exists(): raise FileNotFoundError(f"Raw CSV not found: {args.raw}")

    raw_columns=list(pd.read_csv(args.raw, nrows=0, encoding="utf-8-sig").columns)
    candidate_code_cols=[c for c in raw_columns if re.search(r"(^|[^a-z])(code|oiics|eventcode|naturecode|sourcecode)([^a-z]|$)", str(c), re.I)]
    candidate_title_cols=[c for c in raw_columns if "title" in str(c).casefold()]
    date_col = next((c for c in raw_columns if re.sub(r"[^a-z0-9]", "", str(c).casefold()) in {"eventdate", "dateofevent", "date"}), None)
    raw_date_summary = None
    if date_col:
        dates = pd.to_datetime(pd.read_csv(args.raw, usecols=[date_col], dtype=str, encoding="utf-8-sig")[date_col], errors="coerce")
        valid_dates = dates.dropna()
        raw_date_summary = {
            "date_column": date_col,
            "valid_date_rows": int(valid_dates.size),
            "invalid_or_missing_date_rows": int(dates.isna().sum()),
            "min_date": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None,
            "max_date": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None,
            "counts_by_month_in_2025": {str(k): int(v) for k, v in valid_dates[valid_dates.dt.year == 2025].dt.to_period("M").astype(str).value_counts().sort_index().items()},
        }

    train=pd.read_csv(train_path, dtype=str, keep_default_na=False)
    if not {"prompt","completion"}.issubset(train.columns):
        raise ValueError(f"Train file must have prompt/completion columns; found {list(train.columns)}")
    train_targets=[]
    for i, raw in enumerate(train["completion"],1):
        try: obj=json.loads(raw)
        except Exception as e: raise ValueError(f"Invalid train completion on row {i}: {e}")
        train_targets.append(obj)
    dev=read_jsonl(dev_path); test=read_jsonl(gold_path)
    partitions={
        "train": train_targets,
        "dev": [x.get("ground_truth",{}) for x in dev],
        "test_2025": [x.get("ground_truth",{}) for x in test],
    }

    outdir=PROC/"diagnostics"; outdir.mkdir(parents=True,exist_ok=True)
    all_counts={}; rare_rows=[]; alias_rows=[]
    for field in FIELDS:
        all_counts[field]={}
        for split, rows in partitions.items():
            vals=[str(r.get(field,"Not coded")).strip() or "Not coded" for r in rows]
            counts=pd.Series(vals,dtype="string").value_counts()
            all_counts[field][split]={str(k):int(v) for k,v in counts.items()}
            for label,count in counts.items():
                if int(count) < 50:
                    rare_rows.append({"field":field,"split":split,"label":str(label),"count":int(count)})
        labels=sorted({label for d in all_counts[field].values() for label in d})
        groups=defaultdict(list)
        for label in labels: groups[norm_alias(label)].append(label)
        for normalised, originals in groups.items():
            if len(originals)>1:
                alias_rows.append({"field":field,"normalised_key":normalised,"candidate_titles":" || ".join(originals),
                                   "instruction":"REVIEW ONLY - do not merge without checking OIICS codes/manual"})

    summary={
        "raw_file":str(args.raw),
        "raw_row_count_not_recomputed": "see data_audit.json",
        "raw_column_names":raw_columns,
        "candidate_code_or_oiics_columns":candidate_code_cols,
        "candidate_title_columns":candidate_title_cols,
        "raw_date_summary":raw_date_summary,
        "prepared_split_counts":{"train":len(train_targets),"dev":len(dev),"test_2025":len(test)},
        "label_cardinalities":{
            field:{split:len(counts) for split,counts in splits.items()}
            for field,splits in all_counts.items()
        },
        "important":"Title aliases are flagged, never merged. If raw code fields exist, modify preparation to train/evaluate on the official code plus title. Keep the 2025 test split untouched.",
    }
    (outdir/"diagnostic_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    (outdir/"all_label_counts.json").write_text(json.dumps(all_counts,indent=2,ensure_ascii=False),encoding="utf-8")
    pd.DataFrame(alias_rows).to_csv(outdir/"possible_title_aliases_review_only.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(rare_rows).to_csv(outdir/"rare_labels_under_50.csv",index=False,encoding="utf-8-sig")
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print(f"\nDetailed diagnostics saved in: {outdir}")
    print("Review candidate code columns first. Do NOT merge labels solely because their titles look similar.")
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr); raise SystemExit(1)

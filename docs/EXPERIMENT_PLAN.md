# SafeTrace Experiment Plan

## Hypothesis

Supervised fine-tuning on 2024 OSHA severe-injury narratives paired with numeric OIICS codes improves structured code prediction on later 2025 narratives versus the same unmodified base model.

## Classification scope

Primary experiment uses the 2024–2025 code block only. OSHA's 2022–2023 SIR annual report says 2023 SIR data used OIICS v2.01; OSHA's 2024 SIR annual report says 2024-reported SIR data used v3.0. Do not mix 2023 with 2024–2025 labels. The 2025 block is retained based on internally stable 2024–2025 mappings in the supplied audit; document the lack of an independently cited 2025 version statement.

## Model

Primary candidate: `Qwen/Qwen3.5-9B`, only if it appears in Adaption's live SFT model catalogue at launch. The launch script performs this check.

## Splits

- Train: 2024-01-01 to 2024-09-30.
- Development: 2024-10-01 to 2024-12-31.
- Final test: 2025-01-01 to 2025-12-31.

Do not tune against the 2025 test labels. Use development results for prompt/training decisions. Save base test predictions before training; save adapted test predictions before opening `test_gold.jsonl`.

## Target schema

Exactly five numeric code string keys: `event_code`, `nature_code`, `body_part_code`, `source_code`, `secondary_source_code`. The model does not generate title strings. The codebook from training/development data is a descriptive lookup only, not an authoritative replacement for the BLS manual.

## Baselines and metrics

1. Frozen base model with deterministic decoding.
2. Adapted model with identical prompts and decoding settings.

Primary metrics:
- Exact-match accuracy across all five codes.
- Per-field accuracy, macro-F1 and weighted-F1.
- Per-class precision, recall, F1 and support.
- Strict valid JSON/code rate (exactly five keys; every value a numeric string).
- Count and performance for test codes unseen in training.
- Paired bootstrap 95% interval for adapted-minus-base exact match.

Do not claim hierarchical partial credit from string prefixes. Use official OIICS parent-child relations only if extracted from an authoritative code tree.

## Training

- Upload only `train.csv` to Adaption.
- Use SFT/AutoScientist; start with one conservative run and review the result.
- Never upload development or test files to training.
- Record model ID, Adaption dataset/run IDs, training parameters, effective row count, checkpoint and credits used.

## Decision rule

A win claim requires independently measured improvement on the untouched 2025 test set without severe regression in important fields. AutoScientist internal win rate alone is insufficient. If the adapted model is worse, disclose that result and revise only using development data.

# SafeTrace Model Card

## Model summary
SafeTrace is an adapted open-weight language model for predicting five numeric OIICS codes from English OSHA severe-injury narratives.

## Intended use
Assist qualified analysts with structured coding suggestions for narratives similar to the training distribution. All outputs require human review.

## Out-of-scope use
Raw CCTV/video understanding, face recognition, identity inference, emotion or intent detection, fault attribution, medical diagnosis, injury severity prediction, or autonomous safety response.

## Training data
OSHA Severe Injury Reports export identified in the project data card. Primary experiment uses 2024 records for training/development and 2025 for temporal testing. 2023 records are excluded from the primary experiment due to the OIICS version difference documented in OSHA SIR annual reports.

## Training procedure
- Base model: record exact ID and revision.
- Adaption method: record exact SFT/AutoScientist settings and version.
- Dataset: record train row count and SHA-256 of source export.
- Checkpoint: record artifact hash and publication revision.

## Evaluation
Report exact-match accuracy across all five codes, per-field accuracy/macro-F1/weighted-F1, per-class support and F1, strict JSON/code validity, unseen test-code behavior, and paired bootstrap confidence interval. Fill these only with actual evaluation results.

## Limitations
OSHA SIR is limited to severe reports under federal OSHA jurisdiction. Administrative labels may be noisy or underdetermined by narrative text. Rare and unseen codes may have poor performance. The model is not a medical, legal, or operational safety authority.

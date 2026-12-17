# Kaggle Notebook Outline

## Title
SafeTrace: Adaptive OIICS Code Prediction from OSHA Severe-Injury Narratives

## Sections
1. Problem statement and research question.
2. OSHA SIR source, coverage and limitations.
3. OIICS version handling: exclude 2023 from the primary experiment; train/dev on 2024; test on 2025.
4. Privacy-aware preparation: narrative plus numeric target codes only.
5. Code-title consistency checks and code cardinality.
6. Frozen base-model inference.
7. Adaption supervised fine-tuning.
8. Adapted-model inference.
9. Paired 2025 evaluation: exact match, per-field metrics, macro-F1, strict JSON/code validity and unseen test codes.
10. Error analysis, limitations and reproducibility.

## Publication guardrails

- Do not upload raw employer/site/address/geocode fields.
- Do not expose the sealed test labels in the notebook before final predictions are fixed.
- Do not claim a performance gain unless it is measured on the same 2025 holdout for both models.
- Do not present illustrative, synthetic or mock test scores as real results.
- Cite OSHA and BLS source documentation and record the dataset hash.

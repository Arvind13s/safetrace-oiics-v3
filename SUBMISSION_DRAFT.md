# SafeTrace — Adaptive OIICS Incident Coding

SafeTrace adapts an open-weight language model to classify OSHA severe-injury incident narratives into five numeric OIICS codes: event/exposure, nature of injury, part of body, primary source, and secondary source.

The project uses real OSHA Severe Injury Report narratives and administrative classification labels. The primary experiment trains and validates on 2024 records and evaluates on a chronologically later 2025 holdout. The 2023 records are excluded because OSHA's 2022–2023 SIR annual report identifies OIICS v2.01 for 2023 SIR data, while OSHA's 2024 SIR annual report identifies OIICS v3.0 for 2024-reported SIR data.

We compare the unmodified base model with the adapted model on identical held-out records using exact match across all five codes, per-field accuracy and macro-F1, strict output validity, unseen-code analysis, and paired bootstrap intervals.

**Results:** To be completed only after the real baseline and adapted model runs. Do not insert illustrative or mock metrics.

**Limitations:** OSHA SIR covers severe reports under federal OSHA jurisdiction, not every workplace injury or jurisdiction. Outputs are assistive classification suggestions and require human review. The model does not process video, infer intent, assign blame, diagnose injuries, or make safety decisions.

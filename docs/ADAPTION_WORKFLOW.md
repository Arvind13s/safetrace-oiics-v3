# Adaption Workflow

1. Prepare `data/processed/train.csv` with `scripts/prepare_oiics_dataset.py`.
2. Inspect `data/processed/data_audit.json`; confirm 2024 train/dev and 2025 test counts and no code-to-title conflicts.
3. Run `python scripts/launch_adaption_training.py --dry-run`.
4. Save frozen base-model predictions before the fine-tuning run.
5. Set `ADAPTION_API_KEY` in the local shell only.
6. Launch SFT with `python scripts/launch_adaption_training.py --launch`.
7. Preserve the Adaption dataset ID, run ID, training configuration, platform results, checkpoint and credit usage.
8. Extract the checkpoint, generate adapted predictions over the identical 2025 prompt set, and evaluate with `scripts/evaluate_safetrace.py`.

Upload only `train.csv`. Do not upload dev or test artifacts to the training platform. A model is not considered improved based solely on AutoScientist's internal win rate; the paired, independent 2025 evaluation is required.

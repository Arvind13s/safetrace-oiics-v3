# Changelog

## Revised data pipeline

- Corrected the OSHA SIR version handling: exclude 2023 from the primary experiment; use 2024 training/development and 2025 temporal test.
- Switched model targets from descriptive title strings to numeric OIICS code strings.
- Added validation that one code does not map to multiple titles in the selected 2024–2025 block.
- Kept code strings as strings, preserving leading zeros.
- Added train-seen versus test-unseen code reporting.
- Hashed OSHA record IDs in evaluation artifacts; the raw ID is not sent to the training platform or model.
- Avoided dropping distinct records merely because their narratives repeat; exact repeated narratives are deduplicated only when labels agree, while conflicting duplicates are excluded.
- Updated inference evaluation to strict numeric-code JSON and paired base-versus-adapted comparison.
- Renamed scripts to descriptive filenames without numeric prefixes.

The code was smoke-tested on synthetic records. Those mock checks validate script execution only and are not SafeTrace training or benchmark results.

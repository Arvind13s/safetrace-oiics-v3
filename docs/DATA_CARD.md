# SafeTrace Data Card

## Source

User-provided export named `January2015toDecember2025.csv`, described as an OSHA Severe Injury Reports export. Its audit reports 106,827 rows and event dates from 2015-01-01 through 2025-12-31. Preserve the source file and SHA-256 fingerprint in the experiment record. Verify the exact download URL and checksum before public release; the live OSHA dashboard may show a different rolling coverage window.

## Scope

OSHA severe injury reports: work-related inpatient hospitalizations, amputations, and losses of an eye reported by employers under federal OSHA jurisdiction. This is not representative of all U.S. workers, all jurisdictions, routine injuries, or near misses.

## Fields used

- `Final Narrative` as model input.
- Numeric `Event`, `Nature`, `Part of Body`, `Source`, and `Secondary Source` as targets.
- Corresponding title columns only for a descriptive lookup/codebook.
- `EventDate` for version-aware filtering and chronological splitting.
- OSHA `ID` only as a join key for prediction/evaluation artifacts.

## Fields excluded from prompts and targets

Employer, address, city, state, ZIP, latitude/longitude, inspection identifiers, establishment metadata and other location/organization fields.

## OIICS version handling

OSHA's 2022–2023 SIR annual report states that v2.01 codes were used for SIR data in 2022 and 2023. OSHA's 2024 SIR annual report states that v3.0 codes were used for SIR data reported in 2024. The supplied audit shows the 2023 annual block is internally consistent but its code/title vocabulary conflicts with the later block when combined; the 2024–2025 block is internally stable code-to-title-wise. Therefore, the primary experiment excludes 2023 and uses 2024 to train/develop and 2025 as a later holdout.

The 2025 block's mapping stability is observed in the supplied dataset audit; this card does not claim an independently retrieved 2025 OSHA annual report version statement. Confirm the exact current codebook against the BLS OIICS 3 manual before claiming full taxonomy validation.

## Splits

- Train: 2024-01-01 through 2024-09-30.
- Development: 2024-10-01 through 2024-12-31.
- Test: 2025-01-01 through 2025-12-31.

Actual counts are emitted by `data/processed/data_audit.json`; do not hard-code expected counts in publications. The script removes exact duplicate records by ID, excludes conflicting duplicate IDs, and deduplicates exact normalized narratives only when labels agree. Exact narratives with conflicting target codes are excluded.

## Label format

Five numeric code strings are the model targets. Titles are not targets because display titles may be version-specific or may map to more than one code. Code strings are not converted to integers; leading zeros are preserved.

## Known limitations

- Administrative labels are not perfect ground truth.
- Text may omit information required for a code; code prediction can be underdetermined.
- Rare and unseen categories may be difficult; unseen 2025 codes are counted separately.
- English-language narratives only.
- Severe reported incidents only, federal OSHA jurisdiction only.
- No raw video, images, or personally identifying establishment information is used.

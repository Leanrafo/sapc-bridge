# Patient profiles

## What are patient profiles?

Per-subject runtime configuration files derived from the offline cohort
analysis (`sapc_event_based_v2_bands.py` + `run_cohort_exploratory.py`).
Each YAML captures the provisional regime, best mode, best band, runtime
weights and confidence levels. A combined `patient_profiles.json` file
aggregates all profiles for easy ingestion by downstream code (Unity
visualizer, runtime orchestration).

## Scientific disclaimer

- Regime labels (ERD-like / ERS-like / Mixed) are **provisional and
  heuristic**. They are computed from the sign pattern of normalized
  imagery-minus-break bandpower, not from a formal ERD/ERS time-locked
  analysis.
- Classification is based on **beta sign patterns**, with mu used as a
  secondary check. These are not validated neurophysiological markers.
- These profiles are intended for **runtime prototyping and hackathon
  demos**, not for clinical deployment.

## How weights are assigned

- `ERD-like`: imagery = 1.0, post = 0.0
- `ERS-like`: imagery = 0.2, post = 0.8
- `Mixed`: data-derived when the subject has strong beta values
  (`imagery = n_pos_strong_beta / (n_pos_strong_beta + n_neg_strong_beta)`,
  using |v| > 0.05 as "strong"); otherwise placeholder 0.5 / 0.5.

Weights always sum to 1.0.

## Threshold

`threshold = 0.70` is a **runtime placeholder** for future adaptive
control logic. It is not a clinically validated threshold. Every profile
includes a note making this explicit.

## Exclusions

- `sub-05` is a **functional byte-duplicate** of `sub-04` on C3/Cz/C4
  (identical per-channel MD5). Excluded by default. Override with
  `--include-sub05`.
- `sub-49` is a **near-duplicate** of `sub-47` on C3/Cz/C4 (correlations
  >= 0.9995 across all three channels, mean |difference| ~1e-8 V).
  Excluded by default. Override with `--include-sub49`.

Both exclusions are hardcoded by subject ID and do not rely on any
duplicate-flag column being present in the CSV.

## Confidence levels

- `confidence.regime`:
  - Count beta values with magnitude > 0.05.
  - `dominance_ratio = |n_pos - n_neg| / (n_pos + n_neg)`.
  - `high` if > 0.50, `medium` if 0.20-0.50, `low` if < 0.20.
  - Downgraded to `low` if the regime was inferred (not read from CSV).
- `confidence.best_mode`:
  - Compute the "informative value" for each of SAPC / CZ / GLOBAL using
    the same rule used for best_mode selection (max positive for
    ERD/Mixed; max positive or |max negative| for ERS).
  - `diff = top - second`.
  - `high` if > 0.10, `medium` if 0.03-0.10, `low` if < 0.03.
  - `low` if `best_mode = None`.

## How to regenerate

```bash
python3 python/generate_patient_profiles.py \
    --csv ~/Desktop/sapc_cohort_exploratory_49.csv
```

Optional flags:

- `--outdir python/patient_profiles` (default: this directory)
- `--include-sub05` — include sub-05 with duplicate note
- `--include-sub49` — include sub-49 with near-duplicate note
- `--include-duplicates` — include subjects flagged duplicate in CSV metadata
- `--verbose` — verbose parsing warnings

Last generation snapshot:
- profiles written: 48
- ERD-like: 3
- ERS-like: 24
- Mixed: 21

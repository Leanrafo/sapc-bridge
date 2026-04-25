#!/usr/bin/env python3
"""
generate_patient_profiles.py
============================
Generate per-subject patient profile YAML files + a combined JSON from the
exploratory band-separated cohort CSV (run_cohort_exploratory.py output).

By default excludes sub-05 (byte-duplicate of sub-04 on C3/Cz/C4) and
sub-49 (near-duplicate of sub-47 on C3/Cz/C4, corr >= 0.9995).
Override with --include-sub05 / --include-sub49.

Usage:
  python3 python/generate_patient_profiles.py \\
      --csv ~/Desktop/sapc_cohort_exploratory_49.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import yaml  # PyYAML
except ImportError:
    print("ERROR: PyYAML is required. Install with: pip install pyyaml",
          file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

DEFAULT_CSV = "~/Desktop/sapc_cohort_exploratory_49.csv"
DEFAULT_OUTDIR = Path(__file__).resolve().parent / "patient_profiles"

# Subjects excluded by default (hardcoded; NOT derived from CSV metadata).
HARDCODED_EXCLUSIONS = {
    "sub-05": ("Included via --include-sub05. "
               "Note: sub-05 is a byte-duplicate of sub-04 on C3/Cz/C4."),
    "sub-49": ("Included via --include-sub49. "
               "Note: sub-49 is a near-duplicate of sub-47 on C3/Cz/C4 "
               "(corr >= 0.9995)."),
}

MODES = ("SAPC", "CZ", "GLOBAL")
BANDS = ("mu", "beta")
SIDES = ("L", "R")
VALUE_COLS = [f"{m}_{b}_{s}" for m in MODES for b in BANDS for s in SIDES]

INFORMATIVE_THR = 0.05
THRESHOLD_PLACEHOLDER = 0.70
THRESHOLD_NOTE = ("Threshold 0.70 is a runtime placeholder for future adaptive "
                  "control.")

REQUIRED_KEYS = ("subject", "paralysis_side", "regime", "best_mode",
                 "best_band", "weights", "threshold", "confidence", "notes",
                 "source")


# --------------------------------------------------------------------------
# Column / value parsing
# --------------------------------------------------------------------------

def _flat(k: str) -> str:
    return re.sub(r"[\s_\-]+", "", k.strip().lower())


def normalize_column_name(col: str) -> str | None:
    """Map a raw column header to a canonical key, or None if unrecognized."""
    f = _flat(col)
    if f in ("subject", "subjectid", "sub", "participant", "participantid"):
        return "subject"
    if f in ("side", "paralysisside"):
        return "side"
    if f in ("regime", "provisionalregime"):
        return "regime"
    if f in ("bestmode",):
        return "best_mode"
    if f in ("duplicate", "dup", "duplicateonc3czc4"):
        return "duplicate"
    if f in ("duplicateof", "dupof"):
        return "duplicate_of"
    m = re.match(r"^(sapc|cz|global)(mu|beta)([lr])$", f)
    if m:
        mode, band, side = m.groups()
        return f"{mode.upper()}_{band}_{side.upper()}"
    return None


def normalize_columns(row: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in row.items():
        if k is None:
            continue
        canonical = normalize_column_name(k)
        if canonical:
            out[canonical] = v
        else:
            out[k] = v  # keep unknowns verbatim (doesn't affect logic)
    return out


def parse_numeric(value: Any, verbose: bool = False, col: str = "") -> float:
    if value is None:
        return 0.0
    s = str(value).strip()
    if not s or s.lower() in ("na", "n/a", "nan", "none", "null"):
        if verbose:
            print(f"  [parse] empty/NA in '{col}' -> 0.0", file=sys.stderr)
        return 0.0
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        if verbose:
            print(f"  [parse] unparseable '{value}' in '{col}' -> 0.0",
                  file=sys.stderr)
        return 0.0


def load_rows(csv_path: Path, verbose: bool = False) -> List[Dict[str, Any]]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [normalize_columns(r) for r in reader]
    if not rows:
        raise SystemExit(f"ERROR: CSV at {csv_path} contains no rows.")
    missing = [c for c in VALUE_COLS if c not in rows[0]]
    if missing:
        raise SystemExit(
            f"ERROR: essential value columns missing from CSV: {missing}\n"
            f"Available columns: {list(rows[0].keys())}"
        )
    for r in rows:
        for c in VALUE_COLS:
            r[c] = parse_numeric(r.get(c), verbose=verbose, col=c)
    return rows


# --------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------

def _beta_values(row: Dict[str, Any]) -> List[float]:
    return [row[f"{m}_beta_{s}"] for m in MODES for s in SIDES]


def _mode_values(row: Dict[str, Any], mode: str,
                 band: str | None = None) -> List[float]:
    if band is None:
        return [row[f"{mode}_{b}_{s}"] for b in BANDS for s in SIDES]
    return [row[f"{mode}_{band}_{s}"] for s in SIDES]


def infer_regime(row: Dict[str, Any]) -> Tuple[str, bool]:
    existing = row.get("regime")
    if existing is not None:
        val = str(existing).strip()
        if val in ("ERD-like", "ERS-like", "Mixed"):
            return val, False
    # conservative inference from beta sign pattern
    beta = _beta_values(row)
    n_pos = sum(1 for v in beta if v > 0)
    n_neg = sum(1 for v in beta if v < 0)
    if n_pos >= 5:
        return "ERD-like", True
    if n_neg >= 5:
        return "ERS-like", True
    return "Mixed", True


def _informative_value(row: Dict[str, Any], mode: str, regime: str) -> float:
    """Return the strongest informative value for a mode, per regime rules."""
    vals = _mode_values(row, mode)
    max_pos = max(vals)
    if regime in ("ERD-like", "Mixed"):
        return max_pos if max_pos > 0 else 0.0
    # ERS-like: prefer positive > threshold; else |max negative|
    if max_pos > INFORMATIVE_THR:
        return max_pos
    negs = [abs(v) for v in vals if v < 0]
    return max(negs) if negs else 0.0


def infer_best_mode(row: Dict[str, Any],
                    regime: str) -> Tuple[str, bool]:
    existing = row.get("best_mode")
    if existing is not None:
        val = str(existing).strip()
        if val in ("SAPC", "CZ", "GLOBAL", "None"):
            return val, False
    scores = {m: _informative_value(row, m, regime) for m in MODES}
    best = max(scores, key=scores.get)
    if scores[best] <= INFORMATIVE_THR:
        return "None", True
    return best, True


def infer_best_band(row: Dict[str, Any], regime: str, best_mode: str) -> str:
    if best_mode == "None":
        return "unknown"
    mu_vals = _mode_values(row, best_mode, "mu")
    beta_vals = _mode_values(row, best_mode, "beta")
    mu_max_pos = max(mu_vals)
    beta_max_pos = max(beta_vals)

    if regime in ("ERD-like", "Mixed"):
        if mu_max_pos <= INFORMATIVE_THR and beta_max_pos <= INFORMATIVE_THR:
            return "unknown"
        if mu_max_pos > beta_max_pos:
            return "mu"
        if beta_max_pos > mu_max_pos:
            return "beta"
        return "unknown"

    # ERS-like
    if mu_max_pos > INFORMATIVE_THR or beta_max_pos > INFORMATIVE_THR:
        if mu_max_pos > beta_max_pos:
            return "mu"
        if beta_max_pos > mu_max_pos:
            return "beta"
        return "unknown"
    # fall back to |max negative|
    mu_neg_mag = max((abs(v) for v in mu_vals if v < 0), default=0.0)
    beta_neg_mag = max((abs(v) for v in beta_vals if v < 0), default=0.0)
    if mu_neg_mag == 0.0 and beta_neg_mag == 0.0:
        return "unknown"
    if mu_neg_mag > beta_neg_mag:
        return "mu"
    if beta_neg_mag > mu_neg_mag:
        return "beta"
    return "unknown"


def compute_weights(row: Dict[str, Any],
                    regime: str) -> Tuple[Dict[str, float], bool]:
    """Returns (weights_dict, used_placeholder_default)."""
    if regime == "ERD-like":
        return {"imagery": 1.0, "post": 0.0}, False
    if regime == "ERS-like":
        return {"imagery": 0.2, "post": 0.8}, False
    # Mixed: derive from strong beta sign balance if possible
    beta = _beta_values(row)
    n_pos = sum(1 for v in beta if v > INFORMATIVE_THR)
    n_neg = sum(1 for v in beta if v < -INFORMATIVE_THR)
    denom = n_pos + n_neg
    if denom == 0:
        return {"imagery": 0.5, "post": 0.5}, True
    frac = n_pos / denom
    imagery = round(frac, 3)
    post = round(1.0 - imagery, 3)  # ensures exact sum to 1.000
    return {"imagery": imagery, "post": post}, False


def infer_confidence(row: Dict[str, Any], regime: str,
                     was_regime_inferred: bool,
                     best_mode: str) -> Dict[str, str]:
    # --- regime confidence ---
    beta = _beta_values(row)
    n_pos = sum(1 for v in beta if v > INFORMATIVE_THR)
    n_neg = sum(1 for v in beta if v < -INFORMATIVE_THR)
    total = n_pos + n_neg
    if total == 0:
        reg_conf = "low"
    else:
        dominance = abs(n_pos - n_neg) / total
        if dominance > 0.50:
            reg_conf = "high"
        elif dominance >= 0.20:
            reg_conf = "medium"
        else:
            reg_conf = "low"
    if was_regime_inferred:
        reg_conf = "low"

    # --- best_mode confidence ---
    if best_mode == "None":
        mode_conf = "low"
    else:
        scores = sorted(
            (_informative_value(row, m, regime) for m in MODES),
            reverse=True,
        )
        diff = scores[0] - scores[1]
        if diff > 0.10:
            mode_conf = "high"
        elif diff >= 0.03:
            mode_conf = "medium"
        else:
            mode_conf = "low"

    return {"regime": reg_conf, "best_mode": mode_conf}


# --------------------------------------------------------------------------
# Profile building
# --------------------------------------------------------------------------

def _normalize_side(raw: Any) -> str:
    if raw is None:
        return "unknown"
    v = str(raw).strip().lower()
    if v in ("left", "l"):
        return "left"
    if v in ("right", "r"):
        return "right"
    return "unknown"


def build_profile(row: Dict[str, Any], csv_path: Path,
                  include_reason: str | None = None) -> Dict[str, Any]:
    subject = str(row.get("subject", "")).strip()
    side = _normalize_side(row.get("side"))

    regime, regime_inferred = infer_regime(row)
    best_mode, _ = infer_best_mode(row, regime)
    best_band = infer_best_band(row, regime, best_mode)
    weights, weights_placeholder = compute_weights(row, regime)
    confidence = infer_confidence(row, regime, regime_inferred, best_mode)

    notes: List[str] = []
    if regime_inferred:
        notes.append("Regime inferred from beta sign pattern.")
    if best_mode == "None":
        notes.append("No mode exceeded informative separation threshold.")
    if best_band == "unknown":
        notes.append("No clear dominant band identified.")
    if regime == "Mixed" and weights_placeholder:
        notes.append("Mixed weights are placeholder defaults.")
    notes.append(THRESHOLD_NOTE)
    if include_reason:
        notes.append(include_reason)

    return {
        "subject": subject,
        "paralysis_side": side,
        "regime": regime,
        "best_mode": best_mode,
        "best_band": best_band,
        "weights": weights,
        "threshold": THRESHOLD_PLACEHOLDER,
        "confidence": confidence,
        "notes": notes,
        "source": {
            "csv": str(csv_path.resolve()),
            "generated_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
        },
    }


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------

def write_yaml(profile: Dict[str, Any], outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{profile['subject']}.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(profile, f, sort_keys=False, allow_unicode=True,
                       default_flow_style=False)
    return path


def write_json(profiles: List[Dict[str, Any]], outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "patient_profiles.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2, sort_keys=False)
    return path


def write_readme(outdir: Path, stats: Dict[str, Any]) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "README.md"
    content = f"""# Patient profiles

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
python3 python/generate_patient_profiles.py \\
    --csv ~/Desktop/sapc_cohort_exploratory_49.csv
```

Optional flags:

- `--outdir python/patient_profiles` (default: this directory)
- `--include-sub05` — include sub-05 with duplicate note
- `--include-sub49` — include sub-49 with near-duplicate note
- `--include-duplicates` — include subjects flagged duplicate in CSV metadata
- `--verbose` — verbose parsing warnings

Last generation snapshot:
- profiles written: {stats['profiles_written']}
- ERD-like: {stats['regime_counts'].get('ERD-like', 0)}
- ERS-like: {stats['regime_counts'].get('ERS-like', 0)}
- Mixed: {stats['regime_counts'].get('Mixed', 0)}
"""
    with path.open("w", encoding="utf-8") as f:
        f.write(content)
    return path


# --------------------------------------------------------------------------
# Summary + sanity
# --------------------------------------------------------------------------

def print_summary(stats: Dict[str, Any]) -> None:
    print()
    print("=" * 72)
    print(" PATIENT PROFILES — GENERATION SUMMARY")
    print("=" * 72)
    print(f"  input CSV:        {stats['csv_path']}")
    print(f"  subjects read:    {stats['subjects_read']}")
    excluded_line = ', '.join(stats['excluded']) if stats['excluded'] else '(none)'
    print(f"  subjects excluded: {excluded_line}")
    print(f"  profiles written: {stats['profiles_written']}")
    print(f"  output directory: {stats['outdir']}")
    print()
    print("  regime counts:")
    for k in ("ERD-like", "ERS-like", "Mixed"):
        print(f"    {k:9s}: {stats['regime_counts'].get(k, 0)}")
    print("  best_mode counts:")
    for k in ("SAPC", "CZ", "GLOBAL", "None"):
        print(f"    {k:6s}: {stats['best_mode_counts'].get(k, 0)}")
    print("  best_band counts:")
    for k in ("mu", "beta", "unknown"):
        print(f"    {k:7s}: {stats['best_band_counts'].get(k, 0)}")
    print("  confidence — regime:")
    for k in ("high", "medium", "low"):
        print(f"    {k:6s}: {stats['regime_conf_counts'].get(k, 0)}")
    print("  confidence — best_mode:")
    for k in ("high", "medium", "low"):
        print(f"    {k:6s}: {stats['best_mode_conf_counts'].get(k, 0)}")


def sanity_check(stats: Dict[str, Any], cohort_mode: str,
                 profiles: List[Dict[str, Any]],
                 subjects_in_csv: set,
                 args: argparse.Namespace) -> None:
    def warn(msg: str) -> None:
        print(f"WARNING: {msg}", file=sys.stderr)

    written = stats["profiles_written"]

    # --- consistency: counts must sum to the number of profiles written ---
    r_sum = sum(stats["regime_counts"].values())
    if r_sum != written:
        warn(f"regime counts sum mismatch. Expected {written}, got {r_sum}.")
    m_sum = sum(stats["best_mode_counts"].values())
    if m_sum != written:
        warn(f"best_mode counts sum mismatch. Expected {written}, got {m_sum}.")
    b_sum = sum(stats["best_band_counts"].values())
    if b_sum != written:
        warn(f"best_band counts sum mismatch. Expected {written}, got {b_sum}.")

    # --- adaptive expected profile count (from actual CSV contents) ---
    present_hc_excl = set()
    if "sub-05" in subjects_in_csv and not args.include_sub05:
        present_hc_excl.add("sub-05")
    if "sub-49" in subjects_in_csv and not args.include_sub49:
        present_hc_excl.add("sub-49")
    expected_adaptive = len(subjects_in_csv) - len(present_hc_excl)
    if written != expected_adaptive:
        warn(f"profile count mismatch. Expected {expected_adaptive} "
             f"(= {len(subjects_in_csv)} subjects in CSV minus "
             f"{len(present_hc_excl)} hardcoded exclusions present: "
             f"{sorted(present_hc_excl) or 'none'}), got {written}.")

    # --- strict canonical check (only applies when the CSV matches the
    #     spec assumption: 49 subjects including both sub-05 and sub-49) ---
    canonical_counts = {
        "default":        47,
        "include_sub05":  48,
        "include_sub49":  48,
        "include_both":   49,
    }
    canonical_applies = (
        len(subjects_in_csv) == 49
        and "sub-05" in subjects_in_csv
        and "sub-49" in subjects_in_csv
    )
    if canonical_applies:
        strict = canonical_counts[cohort_mode]
        if written != strict:
            warn(f"canonical profile count for cohort mode '{cohort_mode}' "
                 f"mismatch. Expected {strict}, got {written}.")

    # --- per-profile checks ---
    for p in profiles:
        s = p["weights"]["imagery"] + p["weights"]["post"]
        if abs(s - 1.0) > 0.001:
            warn(f"{p['subject']} weights do not sum to 1.0. Expected 1.0, "
                 f"got {s:.4f}.")
        missing = [k for k in REQUIRED_KEYS if k not in p]
        if missing:
            warn(f"{p['subject']} missing required YAML keys. Expected all of "
                 f"{list(REQUIRED_KEYS)}, missing {missing}.")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def determine_cohort_mode(args: argparse.Namespace) -> str:
    if args.include_sub05 and args.include_sub49:
        return "include_both"
    if args.include_sub05:
        return "include_sub05"
    if args.include_sub49:
        return "include_sub49"
    return "default"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV,
                    help="Input exploratory cohort CSV")
    ap.add_argument("--outdir", default=str(DEFAULT_OUTDIR),
                    help="Output directory")
    ap.add_argument("--include-sub05", action="store_true",
                    help="Include sub-05 (byte-duplicate of sub-04) with note")
    ap.add_argument("--include-sub49", action="store_true",
                    help="Include sub-49 (near-duplicate of sub-47) with note")
    ap.add_argument("--include-duplicates", action="store_true",
                    help="Include subjects flagged duplicate in CSV metadata")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)
    outdir = Path(args.outdir).expanduser().resolve()

    rows = load_rows(csv_path, verbose=args.verbose)

    excluded: List[str] = []
    profiles: List[Dict[str, Any]] = []
    for row in rows:
        subject = str(row.get("subject", "")).strip()
        if not subject:
            continue

        include_reason: str | None = None
        if subject == "sub-05":
            if not args.include_sub05:
                excluded.append(subject)
                continue
            include_reason = HARDCODED_EXCLUSIONS["sub-05"]
        elif subject == "sub-49":
            if not args.include_sub49:
                excluded.append(subject)
                continue
            include_reason = HARDCODED_EXCLUSIONS["sub-49"]

        # Optional: respect a "duplicate" column if present and the flag is off.
        dup_flag = str(row.get("duplicate", "")).strip().lower()
        if dup_flag in ("yes", "true", "1") and not args.include_duplicates:
            if subject not in excluded:
                excluded.append(subject)
            continue

        profiles.append(build_profile(row, csv_path,
                                      include_reason=include_reason))

    outdir.mkdir(parents=True, exist_ok=True)
    for stale in outdir.glob("sub-*.yaml"):
        stale.unlink()

    for p in profiles:
        write_yaml(p, outdir)
    json_path = write_json(profiles, outdir)

    regime_counts = Counter(p["regime"] for p in profiles)
    best_mode_counts = Counter(p["best_mode"] for p in profiles)
    best_band_counts = Counter(p["best_band"] for p in profiles)
    regime_conf_counts = Counter(p["confidence"]["regime"] for p in profiles)
    best_mode_conf_counts = Counter(p["confidence"]["best_mode"]
                                    for p in profiles)

    stats = {
        "csv_path": str(csv_path),
        "subjects_read": len(rows),
        "excluded": excluded,
        "profiles_written": len(profiles),
        "outdir": str(outdir),
        "regime_counts": regime_counts,
        "best_mode_counts": best_mode_counts,
        "best_band_counts": best_band_counts,
        "regime_conf_counts": regime_conf_counts,
        "best_mode_conf_counts": best_mode_conf_counts,
    }

    subjects_in_csv = {str(r.get("subject", "")).strip() for r in rows
                       if str(r.get("subject", "")).strip()}

    write_readme(outdir, stats)
    print_summary(stats)
    sanity_check(stats, determine_cohort_mode(args), profiles,
                 subjects_in_csv, args)

    print(f"\n  combined JSON:    {json_path}")


if __name__ == "__main__":
    main()

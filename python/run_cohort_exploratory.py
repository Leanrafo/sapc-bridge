#!/usr/bin/env python3
"""
Exploratory cohort driver (49 subjects, sub-05 excluded).

Wraps sapc_event_based_v2_bands.py to:
  - hash C3/Cz/C4 for functional-duplicate detection
  - compute 12 imagery-minus-break values per subject (mu/beta x 3 modes x L/R)
  - apply the 20-subject classification rules (Regime, Best_mode) UNCHANGED
  - emit master table + numeric summary + side summary + top-10 separators

Classification rules (from 20-subject main cohort, frozen):
  Regime:
    ERD-like  if >= 5/6 beta values are positive
    ERS-like  if >= 5/6 beta values are negative AND mu is not strongly opposing (<= 5/6 positive)
    Mixed     otherwise
  Best_mode:
    mode (SAPC|CZ|GLOBAL) with highest positive L/R across mu+beta, threshold +0.05
    None if no mode has any value > +0.05
    Tie broken by mean of positives for that mode.
"""

import hashlib
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sapc_event_based_v2_bands import BANDS, compute_subject_diffs  # noqa: E402

DATASET = Path("~/Downloads/stroke_dataset").expanduser()
EVENTS_TSV = DATASET / "task-motor-imagery_events.tsv"
PARTICIPANTS_TSV = DATASET / "participants.tsv"

BETA_POS_THR = 5  # >= 5/6 beta positive -> ERD-like
BETA_NEG_THR = 5  # >= 5/6 beta negative -> ERS-like
MU_OPPOSE_THR = 5  # mu strongly opposing if >= 5/6 opposite sign
BEST_MODE_THR = 0.05


def hash_c3_cz_c4(subject):
    p = DATASET / "edffile" / subject / "eeg" / f"{subject}_task-motor-imagery_eeg.edf"
    raw = mne.io.read_raw_edf(str(p), preload=True, verbose=False)
    raw.pick(["C3", "Cz", "C4"])
    d = raw.get_data()
    return hashlib.md5(d.tobytes()).hexdigest()


def classify_regime(mu_vals, beta_vals):
    beta_pos = sum(1 for v in beta_vals if v > 0)
    beta_neg = sum(1 for v in beta_vals if v < 0)
    mu_pos = sum(1 for v in mu_vals if v > 0)
    mu_neg = sum(1 for v in mu_vals if v < 0)

    if beta_pos >= BETA_POS_THR:
        # strong positive beta; mu opposing only if overwhelmingly negative
        if mu_neg >= MU_OPPOSE_THR:
            return "Mixed"
        return "ERD-like"
    if beta_neg >= BETA_NEG_THR:
        if mu_pos >= MU_OPPOSE_THR:
            return "Mixed"
        return "ERS-like"
    return "Mixed"


def pick_best_mode(row):
    modes = {
        "SAPC":   [row["SAPC_mu_L"], row["SAPC_mu_R"], row["SAPC_beta_L"], row["SAPC_beta_R"]],
        "CZ":     [row["CZ_mu_L"], row["CZ_mu_R"], row["CZ_beta_L"], row["CZ_beta_R"]],
        "GLOBAL": [row["GLOBAL_mu_L"], row["GLOBAL_mu_R"], row["GLOBAL_beta_L"], row["GLOBAL_beta_R"]],
    }
    candidates = []
    for name, vals in modes.items():
        max_v = max(vals)
        if max_v > BEST_MODE_THR:
            pos = [v for v in vals if v > 0]
            mean_pos = float(np.mean(pos)) if pos else 0.0
            candidates.append((max_v, mean_pos, name))
    if not candidates:
        return "None"
    candidates.sort(reverse=True)  # by max_v, then mean_pos
    return candidates[0][2]


def main():
    participants = pd.read_csv(PARTICIPANTS_TSV, sep="\t")
    all_subjects = sorted(participants["Participant_ID"].tolist())

    # Exclude known duplicate sub-05
    subjects = [s for s in all_subjects if s != "sub-05"]

    events_df = pd.read_csv(EVENTS_TSV, sep="\t")
    side_lookup = dict(zip(participants["Participant_ID"], participants["ParalysisSide"]))

    # Step 1: hash C3/Cz/C4 for duplicate detection
    print(f"Hashing C3/Cz/C4 for {len(subjects)} subjects...", file=sys.stderr)
    hashes = {}
    for s in subjects:
        hashes[s] = hash_c3_cz_c4(s)

    from collections import defaultdict
    group_by_hash = defaultdict(list)
    for s, h in hashes.items():
        group_by_hash[h].append(s)

    duplicate_of = {}  # maps each dup (non-canonical) -> canonical (first-sorted)
    duplicate_flag = {s: False for s in subjects}
    for h, grp in group_by_hash.items():
        if len(grp) > 1:
            canonical = sorted(grp)[0]
            for other in sorted(grp)[1:]:
                duplicate_of[other] = canonical
                duplicate_flag[other] = True

    # Step 2: compute 12 values per subject
    print(f"Computing band diffs for {len(subjects)} subjects...", file=sys.stderr)
    rows = []
    for i, s in enumerate(subjects, 1):
        edf = DATASET / "edffile" / s / "eeg" / f"{s}_task-motor-imagery_eeg.edf"
        mu = compute_subject_diffs(edf, events_df, BANDS["mu"])
        beta = compute_subject_diffs(edf, events_df, BANDS["beta"])
        row = {
            "Subject": s,
            "ParalysisSide": side_lookup.get(s, "?"),
            "Duplicate_on_C3CzC4": "yes" if duplicate_flag[s] else "no",
            "Duplicate_of": duplicate_of.get(s, ""),
            "SAPC_mu_L":      mu["SAPC_L"],
            "SAPC_mu_R":      mu["SAPC_R"],
            "SAPC_beta_L":    beta["SAPC_L"],
            "SAPC_beta_R":    beta["SAPC_R"],
            "CZ_mu_L":        mu["CZ_L"],
            "CZ_mu_R":        mu["CZ_R"],
            "CZ_beta_L":      beta["CZ_L"],
            "CZ_beta_R":      beta["CZ_R"],
            "GLOBAL_mu_L":    mu["GLOBAL_L"],
            "GLOBAL_mu_R":    mu["GLOBAL_R"],
            "GLOBAL_beta_L":  beta["GLOBAL_L"],
            "GLOBAL_beta_R":  beta["GLOBAL_R"],
        }
        mu_vals = [row["SAPC_mu_L"], row["SAPC_mu_R"], row["CZ_mu_L"], row["CZ_mu_R"],
                   row["GLOBAL_mu_L"], row["GLOBAL_mu_R"]]
        beta_vals = [row["SAPC_beta_L"], row["SAPC_beta_R"], row["CZ_beta_L"], row["CZ_beta_R"],
                     row["GLOBAL_beta_L"], row["GLOBAL_beta_R"]]
        row["Provisional_regime"] = classify_regime(mu_vals, beta_vals)
        row["Best_mode"] = pick_best_mode(row)
        rows.append(row)
        print(f"  [{i}/{len(subjects)}] {s}", file=sys.stderr)

    df = pd.DataFrame(rows)

    # Save CSV for reproducibility
    out_csv = Path.home() / "Desktop" / "sapc_cohort_exploratory_49.csv"
    df.to_csv(out_csv, index=False, float_format="%.3f")
    print(f"CSV saved: {out_csv}", file=sys.stderr)

    # ----- A. Master table -----
    print("\n" + "=" * 110)
    print(" A. FULL EXPLORATORY MASTER TABLE (49 subjects, sub-05 excluded as dup of sub-04)")
    print("=" * 110)
    cols_float = [c for c in df.columns if c.startswith(("SAPC_", "CZ_", "GLOBAL_"))]
    for c in cols_float:
        df[c] = df[c].map(lambda v: f"{v:+.3f}")
    print(df.to_string(index=False))

    # ----- B. Numeric summary -----
    print("\n" + "=" * 60)
    print(" B. NUMERIC SUMMARY")
    print("=" * 60)
    n_dup = sum(1 for r in rows if r["Duplicate_on_C3CzC4"] == "yes")
    n_erd = sum(1 for r in rows if r["Provisional_regime"] == "ERD-like")
    n_ers = sum(1 for r in rows if r["Provisional_regime"] == "ERS-like")
    n_mixed = sum(1 for r in rows if r["Provisional_regime"] == "Mixed")
    n_sapc = sum(1 for r in rows if r["Best_mode"] == "SAPC")
    n_cz = sum(1 for r in rows if r["Best_mode"] == "CZ")
    n_global = sum(1 for r in rows if r["Best_mode"] == "GLOBAL")
    n_none = sum(1 for r in rows if r["Best_mode"] == "None")
    print(f"  total subjects processed:        {len(rows)}")
    print(f"  functional duplicates (C3/Cz/C4): {n_dup}")
    print(f"  ERD-like:                        {n_erd}")
    print(f"  ERS-like:                        {n_ers}")
    print(f"  Mixed:                           {n_mixed}")
    print(f"  Best_mode = SAPC:                {n_sapc}")
    print(f"  Best_mode = CZ:                  {n_cz}")
    print(f"  Best_mode = GLOBAL:              {n_global}")
    print(f"  Best_mode = None:                {n_none}")

    # ----- C. Side summary -----
    print("\n" + "=" * 60)
    print(" C. SIDE SUMMARY")
    print("=" * 60)
    for side in ("left", "right"):
        sub = [r for r in rows if r["ParalysisSide"] == side]
        erd = sum(1 for r in sub if r["Provisional_regime"] == "ERD-like")
        ers = sum(1 for r in sub if r["Provisional_regime"] == "ERS-like")
        mx = sum(1 for r in sub if r["Provisional_regime"] == "Mixed")
        print(f"  {side:5s} paralysis (n={len(sub)}): ERD-like={erd}  ERS-like={ers}  Mixed={mx}")

    # ----- D & E. Top-10 beta separators -----
    def max_abs_beta(r):
        return max(abs(v) for v in (r["SAPC_beta_L"], r["SAPC_beta_R"],
                                    r["CZ_beta_L"], r["CZ_beta_R"],
                                    r["GLOBAL_beta_L"], r["GLOBAL_beta_R"]))
    def max_pos_beta(r):
        return max((r["SAPC_beta_L"], r["SAPC_beta_R"],
                    r["CZ_beta_L"], r["CZ_beta_R"],
                    r["GLOBAL_beta_L"], r["GLOBAL_beta_R"]))
    def min_neg_beta(r):
        return min((r["SAPC_beta_L"], r["SAPC_beta_R"],
                    r["CZ_beta_L"], r["CZ_beta_R"],
                    r["GLOBAL_beta_L"], r["GLOBAL_beta_R"]))

    print("\n" + "=" * 60)
    print(" D. TOP 10 POSITIVE BETA SEPARATORS (imagery > break)")
    print("=" * 60)
    pos_sorted = sorted(rows, key=max_pos_beta, reverse=True)[:10]
    print(f"  {'Subject':10s} | {'Side':5s} | {'max_pos_beta':>12s} | {'Best_mode':10s}")
    for r in pos_sorted:
        print(f"  {r['Subject']:10s} | {r['ParalysisSide']:5s} | {max_pos_beta(r):+12.3f} | {r['Best_mode']:10s}")

    print("\n" + "=" * 60)
    print(" E. TOP 10 NEGATIVE BETA SEPARATORS (break > imagery)")
    print("=" * 60)
    neg_sorted = sorted(rows, key=min_neg_beta)[:10]
    print(f"  {'Subject':10s} | {'Side':5s} | {'min_neg_beta':>12s} | {'Best_mode':10s}")
    for r in neg_sorted:
        print(f"  {r['Subject']:10s} | {r['ParalysisSide']:5s} | {min_neg_beta(r):+12.3f} | {r['Best_mode']:10s}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
SAPC Event-Based Analysis — v2
==================================
Fix: common normalization per subject and per mode (LEFT + RIGHT + BREAK pooled).
This allows meaningful comparison between conditions.

Also adds:
  - BREAK segments (value=3) extraction
  - Quick comparison block at the end

Usage:
  python3 sapc_event_based_v2.py --subject sub-01 --dataset-path ~/Downloads/stroke_dataset
"""

import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import mne
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

BAND = (8, 30)


# =========================================================
# HELPERS
# =========================================================

def bandpower(signal, sfreq, band=BAND):
    freqs, psd = welch(signal, fs=sfreq, nperseg=min(len(signal), int(sfreq * 2)))
    idx = (freqs >= band[0]) & (freqs <= band[1])
    return max(float(np.mean(psd[idx])), 1e-20)


def robust_normalize_0_1(x):
    x = np.asarray(x, dtype=float)
    lo = np.percentile(x, 5)
    hi = np.percentile(x, 95)
    if np.isclose(hi - lo, 0):
        return np.full_like(x, 0.5)
    return (np.clip(x, lo, hi) - lo) / (hi - lo)


def mode_metrics(signal, low=0.6, high=0.8, hold_sec=0.5, step_sec=0.5):
    signal = np.asarray(signal, dtype=float)
    in_target = (signal >= low) & (signal <= high)
    time_in_target = np.sum(in_target) * step_sec
    hold_steps = max(1, int(np.ceil(hold_sec / step_sec)))
    activations = 0
    inside = False
    duration = 0
    for v in signal:
        if low <= v <= high:
            duration += 1
            if not inside and duration >= hold_steps:
                activations += 1
                inside = True
        else:
            duration = 0
            inside = False
    variance = float(np.var(signal[in_target])) if np.any(in_target) else float("nan")
    return {
        "activations": activations,
        "time_in_target_s": time_in_target,
        "time_in_target_pct": 100.0 * np.mean(in_target),
        "variance_in_target": variance,
        "score": activations * 10 + int(np.floor(time_in_target)),
    }


def extract_mode_values(df_subset, c3, cz, c4, sfreq):
    sapc_vals, cz_vals, global_vals = [], [], []
    for _, row in df_subset.iterrows():
        start = int((row["onset"] / 1000.0) * sfreq)
        stop = int(((row["onset"] + row["duration"]) / 1000.0) * sfreq)
        seg_c3 = c3[start:stop]
        seg_cz = cz[start:stop]
        seg_c4 = c4[start:stop]
        if len(seg_c3) == 0 or len(seg_cz) == 0 or len(seg_c4) == 0:
            continue
        p_c3 = bandpower(seg_c3, sfreq, BAND)
        p_cz = bandpower(seg_cz, sfreq, BAND)
        p_c4 = bandpower(seg_c4, sfreq, BAND)
        sapc_vals.append(np.log(p_c3) - np.log(p_c4))
        cz_vals.append(np.log(p_cz))
        global_vals.append((np.log(p_c3) + np.log(p_cz) + np.log(p_c4)) / 3.0)
    return np.array(sapc_vals), np.array(cz_vals), np.array(global_vals)


def normalize_three_conditions(left_vals, right_vals, break_vals):
    """Common percentile normalization across all three conditions (same mode)."""
    all_vals = np.concatenate([left_vals, right_vals, break_vals])
    all_norm = robust_normalize_0_1(all_vals)
    n_l, n_r, n_b = len(left_vals), len(right_vals), len(break_vals)
    return all_norm[:n_l], all_norm[n_l:n_l + n_r], all_norm[n_l + n_r:n_l + n_r + n_b]


def summarize_mode(name, raw_values, norm_values, step_sec):
    metrics = mode_metrics(norm_values, step_sec=step_sec)
    print(f"\n{name}:")
    print(f"  n_trials:         {len(raw_values)}")
    print(f"  raw mean ± std:   {np.mean(raw_values):.4f} ± {np.std(raw_values):.4f}")
    print(f"  norm mean ± std:  {np.mean(norm_values):.4f} ± {np.std(norm_values):.4f}")
    print(f"  activations:      {metrics['activations']}")
    print(f"  time in target:   {metrics['time_in_target_s']:.1f}s ({metrics['time_in_target_pct']:.1f}%)")
    if np.isnan(metrics["variance_in_target"]):
        print("  variance in tgt:  NaN")
    else:
        print(f"  variance in tgt:  {metrics['variance_in_target']:.6f}")
    print(f"  score:            {metrics['score']}")
    return metrics


# =========================================================
# MAIN
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True, help="e.g. sub-01")
    parser.add_argument("--dataset-path", default="~/Downloads/stroke_dataset")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path).expanduser()
    subject = args.subject
    edf_path = dataset_path / "edffile" / subject / "eeg" / f"{subject}_task-motor-imagery_eeg.edf"
    events_tsv = dataset_path / "task-motor-imagery_events.tsv"

    print("=" * 60)
    print(" SAPC Event-Based Analysis — v2 (common normalization)")
    print(f" Subject: {subject}")
    print(f" EDF: {edf_path}")
    print(f" Events TSV: {events_tsv}")
    print("=" * 60)

    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    raw.pick(["C3", "Cz", "C4"])
    raw.filter(BAND[0], BAND[1], fir_design="firwin", verbose=False)
    sfreq = raw.info["sfreq"]
    data = raw.get_data()
    c3, cz, c4 = data[0], data[1], data[2]

    events_df = pd.read_csv(events_tsv, sep="\t")

    # value=1 instruction, value=2 imagery, value=3 break
    mi_df = events_df[events_df["value"] == 2].copy()
    left_df = mi_df[mi_df["trial_type"] == 1].copy()
    right_df = mi_df[mi_df["trial_type"] == 2].copy()
    break_df = events_df[events_df["value"] == 3].copy()

    print(f"\nEvent counts:")
    print(f"  Motor imagery (value=2): {len(mi_df)} total")
    print(f"    Left  (trial_type=1):  {len(left_df)}")
    print(f"    Right (trial_type=2):  {len(right_df)}")
    print(f"  Break (value=3):         {len(break_df)}")

    # === Extract raw values ===
    left_sapc, left_cz, left_global = extract_mode_values(left_df, c3, cz, c4, sfreq)
    right_sapc, right_cz, right_global = extract_mode_values(right_df, c3, cz, c4, sfreq)
    break_sapc, break_cz, break_global = extract_mode_values(break_df, c3, cz, c4, sfreq)

    # === Common normalization per mode (LEFT + RIGHT + BREAK pooled) ===
    left_sapc_norm, right_sapc_norm, break_sapc_norm = normalize_three_conditions(
        left_sapc, right_sapc, break_sapc)
    left_cz_norm, right_cz_norm, break_cz_norm = normalize_three_conditions(
        left_cz, right_cz, break_cz)
    left_global_norm, right_global_norm, break_global_norm = normalize_three_conditions(
        left_global, right_global, break_global)

    # === Reports ===
    print("\n" + "-" * 60)
    print(" LEFT IMAGERY")
    print("-" * 60)
    left_sapc_m = summarize_mode("SAPC (LEFT)", left_sapc, left_sapc_norm, step_sec=4.0)
    left_cz_m = summarize_mode("CZ (LEFT)", left_cz, left_cz_norm, step_sec=4.0)
    left_global_m = summarize_mode("GLOBAL (LEFT)", left_global, left_global_norm, step_sec=4.0)

    print("\n" + "-" * 60)
    print(" RIGHT IMAGERY")
    print("-" * 60)
    right_sapc_m = summarize_mode("SAPC (RIGHT)", right_sapc, right_sapc_norm, step_sec=4.0)
    right_cz_m = summarize_mode("CZ (RIGHT)", right_cz, right_cz_norm, step_sec=4.0)
    right_global_m = summarize_mode("GLOBAL (RIGHT)", right_global, right_global_norm, step_sec=4.0)

    print("\n" + "-" * 60)
    print(" BREAK / REST")
    print("-" * 60)
    break_sapc_m = summarize_mode("SAPC (BREAK)", break_sapc, break_sapc_norm, step_sec=2.0)
    break_cz_m = summarize_mode("CZ (BREAK)", break_cz, break_cz_norm, step_sec=2.0)
    break_global_m = summarize_mode("GLOBAL (BREAK)", break_global, break_global_norm, step_sec=2.0)

    # === Quick comparison ===
    print("\n" + "=" * 60)
    print(" QUICK COMPARISON — IMAGERY vs BREAK")
    print(" (all values on same scale per mode)")
    print("=" * 60)
    print(f"\n{'Mode':8s} | {'LEFT (norm)':>14s} | {'RIGHT (norm)':>14s} | {'BREAK (norm)':>14s}")
    print(f"{'-'*8}-+-{'-'*14}-+-{'-'*14}-+-{'-'*14}")
    for name, l, r, b in [
        ("SAPC",   left_sapc_norm,   right_sapc_norm,   break_sapc_norm),
        ("CZ",     left_cz_norm,     right_cz_norm,     break_cz_norm),
        ("GLOBAL", left_global_norm, right_global_norm, break_global_norm),
    ]:
        print(f"{name:8s} | {np.mean(l):6.3f} ± {np.std(l):5.3f} | "
              f"{np.mean(r):6.3f} ± {np.std(r):5.3f} | "
              f"{np.mean(b):6.3f} ± {np.std(b):5.3f}")

    # Mean differences
    print(f"\nMean differences (imagery - break) in common normalized scale:")
    print(f"{'Mode':8s} | {'LEFT - BREAK':>14s} | {'RIGHT - BREAK':>14s}")
    print(f"{'-'*8}-+-{'-'*14}-+-{'-'*14}")
    for name, l, r, b in [
        ("SAPC",   left_sapc_norm,   right_sapc_norm,   break_sapc_norm),
        ("CZ",     left_cz_norm,     right_cz_norm,     break_cz_norm),
        ("GLOBAL", left_global_norm, right_global_norm, break_global_norm),
    ]:
        d_l = np.mean(l) - np.mean(b)
        d_r = np.mean(r) - np.mean(b)
        print(f"{name:8s} | {d_l:+14.3f} | {d_r:+14.3f}")

    # === Plot ===
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.suptitle(f"{subject} — Event-Based v2 (common normalization per mode)", fontsize=13)
    conditions = [
        ("LEFT", left_sapc_norm, left_cz_norm, left_global_norm),
        ("RIGHT", right_sapc_norm, right_cz_norm, right_global_norm),
        ("BREAK", break_sapc_norm, break_cz_norm, break_global_norm),
    ]
    for col, (cond_name, sapc_n, cz_n, glb_n) in enumerate(conditions):
        for row, (mode_name, vals) in enumerate([("SAPC", sapc_n), ("CZ", cz_n), ("GLOBAL", glb_n)]):
            ax = axes[row, col]
            ax.hist(vals, bins=10, color="#2196F3", alpha=0.7)
            ax.axvspan(0.6, 0.8, alpha=0.2, color="#4CAF50")
            ax.set_title(f"{mode_name} {cond_name}")
            ax.set_xlim(-0.05, 1.05)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = Path.home() / "Desktop" / f"{subject}_event_based_v2.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot saved: {out_path}")


if __name__ == "__main__":
    main()

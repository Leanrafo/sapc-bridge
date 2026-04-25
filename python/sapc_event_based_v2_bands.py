#!/usr/bin/env python3
"""
SAPC Event-Based Analysis — v2 (band-separated: mu vs beta)
===========================================================
Same common-normalization pipeline as v2, but run separately for:
  - mu:   8–13 Hz
  - beta: 13–30 Hz

Emits two compact master tables (one per band) across a subject list.
No plots, no per-subject verbose blocks.

Usage:
  python3 sapc_event_based_v2_bands.py \
      --subjects sub-01 sub-02 sub-04 ... \
      --dataset-path ~/Downloads/stroke_dataset
"""

import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

BANDS = {
    "mu":   (8, 13),
    "beta": (13, 30),
}

# sub-04 and sub-05 share byte-identical C3/Cz/C4 data (verified by per-channel MD5).
# Mark sub-05 as duplicate so downstream stats do not double-count it.
DUPLICATES = {"sub-05": "sub-04"}


def bandpower(signal, sfreq, band):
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


def extract_mode_values(df_subset, c3, cz, c4, sfreq, band):
    sapc, cz_v, gl = [], [], []
    for _, row in df_subset.iterrows():
        a = int((row["onset"] / 1000.0) * sfreq)
        b = int(((row["onset"] + row["duration"]) / 1000.0) * sfreq)
        s3, sz, s4 = c3[a:b], cz[a:b], c4[a:b]
        if len(s3) == 0 or len(sz) == 0 or len(s4) == 0:
            continue
        p3 = bandpower(s3, sfreq, band)
        pz = bandpower(sz, sfreq, band)
        p4 = bandpower(s4, sfreq, band)
        sapc.append(np.log(p3) - np.log(p4))
        cz_v.append(np.log(pz))
        gl.append((np.log(p3) + np.log(pz) + np.log(p4)) / 3.0)
    return np.array(sapc), np.array(cz_v), np.array(gl)


def norm3(left, right, brk):
    all_v = np.concatenate([left, right, brk])
    n = robust_normalize_0_1(all_v)
    nl, nr = len(left), len(right)
    return n[:nl], n[nl:nl + nr], n[nl + nr:]


def compute_subject_diffs(edf_path, events_df, band):
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    raw.pick(["C3", "Cz", "C4"])
    raw.filter(band[0], band[1], fir_design="firwin", verbose=False)
    sfreq = raw.info["sfreq"]
    d = raw.get_data()
    c3, cz, c4 = d[0], d[1], d[2]

    mi = events_df[events_df["value"] == 2]
    left_df = mi[mi["trial_type"] == 1]
    right_df = mi[mi["trial_type"] == 2]
    break_df = events_df[events_df["value"] == 3]

    l_s, l_c, l_g = extract_mode_values(left_df, c3, cz, c4, sfreq, band)
    r_s, r_c, r_g = extract_mode_values(right_df, c3, cz, c4, sfreq, band)
    b_s, b_c, b_g = extract_mode_values(break_df, c3, cz, c4, sfreq, band)

    l_sn, r_sn, b_sn = norm3(l_s, r_s, b_s)
    l_cn, r_cn, b_cn = norm3(l_c, r_c, b_c)
    l_gn, r_gn, b_gn = norm3(l_g, r_g, b_g)

    return {
        "SAPC_L":   float(np.mean(l_sn) - np.mean(b_sn)),
        "SAPC_R":   float(np.mean(r_sn) - np.mean(b_sn)),
        "CZ_L":     float(np.mean(l_cn) - np.mean(b_cn)),
        "CZ_R":     float(np.mean(r_cn) - np.mean(b_cn)),
        "GLOBAL_L": float(np.mean(l_gn) - np.mean(b_gn)),
        "GLOBAL_R": float(np.mean(r_gn) - np.mean(b_gn)),
    }


def print_table(band_name, band, rows):
    lo, hi = band
    print()
    print("=" * 96)
    print(f" BAND: {band_name.upper()}  ({lo}–{hi} Hz)")
    print("=" * 96)
    hdr = (f"{'Subject':10s} | {'SAPC_L':>8s} | {'SAPC_R':>8s} | "
           f"{'CZ_L':>8s} | {'CZ_R':>8s} | {'GLOBAL_L':>9s} | {'GLOBAL_R':>9s} | Note")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        note = ""
        if r["Subject"] in DUPLICATES:
            note = f"DUPLICATE of {DUPLICATES[r['Subject']]} (C3/Cz/C4 identical)"
        print(f"{r['Subject']:10s} | "
              f"{r['SAPC_L']:+8.3f} | {r['SAPC_R']:+8.3f} | "
              f"{r['CZ_L']:+8.3f} | {r['CZ_R']:+8.3f} | "
              f"{r['GLOBAL_L']:+9.3f} | {r['GLOBAL_R']:+9.3f} | {note}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--dataset-path", default="~/Downloads/stroke_dataset")
    args = p.parse_args()

    dataset_path = Path(args.dataset_path).expanduser()
    events_df = pd.read_csv(dataset_path / "task-motor-imagery_events.tsv", sep="\t")

    results = {band: [] for band in BANDS}
    for subj in args.subjects:
        edf = dataset_path / "edffile" / subj / "eeg" / f"{subj}_task-motor-imagery_eeg.edf"
        for band_name, band in BANDS.items():
            diffs = compute_subject_diffs(edf, events_df, band)
            diffs["Subject"] = subj
            results[band_name].append(diffs)

    for band_name, band in BANDS.items():
        print_table(band_name, band, results[band_name])


if __name__ == "__main__":
    main()

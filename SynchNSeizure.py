# -*- coding: utf-8 -*-
"""
===============================================================================
Title: EEG seizure analysis & synchrony study toolkit - Bonn dataset
Author: Dipal Shah
File: SynchNSeizure.py
===============================================================================

What it does
------------
- Loads EEG segments per set (Z/O/N/F/S) and stacks them as pseudo-channels.
- Bandpasses into α (8–13 Hz) and β (13–30 Hz).
- Computes:
  1) Cross-frequency PLV (α↔β) within a representative channel over sliding windows.
  2) Mean pairwise PLV (α) across all channel pairs over sliding windows.
- Plots: (A) stacked α/β traces, (B) α↔β PLV time series, (C) across-channel α PLV.
- Prints quick summary stats (mean/max PLV).

Inputs
------
- DATA_ROOT: Path with subfolders Z, O, N, F, S containing .txt EEG files.
- FS: Sampling rate (default 173.61 Hz).
- K_CHANNELS: Number of files to stack as channels (default 8).
- WIN_S, STEP_S: Sliding window length and step in seconds.
- Bands: THETA (4–8), ALPHA (8–13), BETA (13–30), GAMMA (30–60).

Outputs
-------
- Interactive Matplotlib figure per set (no files saved by default).
- Console: mean/max α↔β PLV (rep channel) and mean α PLV across channels.

Usage
-----
- Run as a script after placing Bonn data:
    python SynchNSeizure.py

"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt, hilbert
from itertools import combinations

# -----------------------------
# Config
# -----------------------------
DATA_ROOT = "data/unzipped"   # <-- set to folder containing Z/ O/ N/ F/ S/
SETS = {
    "Z": "Normal (eyes open)",
    "O": "Normal (eyes closed)",
    "N": "Interictal (epileptogenic)",
    "F": "Interictal (opposite hemi)",
    "S": "Ictal (seizure)",
}
FS = 173.61
K_CHANNELS = 8               # how many segments to stack per set
WIN_S, STEP_S = 3.0, 0.5     # sliding window for PLV
# Bands to study
THETA = (4, 8)
ALPHA = (8, 13)
BETA  = (13, 30)
GAMMA = (30, 60)             # low-gamma limit for Bonn

# -----------------------------
# Helpers
# -----------------------------
def list_bonn_files(folder):
    p = Path(folder)
    files = sorted(list(p.glob("*.txt")) + list(p.glob("*.TXT")))
    if not files:
        raise FileNotFoundError(f"No .txt/.TXT files in {folder}")
    return files

def load_segments_as_channels(folder, k):
    files = list_bonn_files(folder)
    k = min(k, len(files))
    xs = [np.loadtxt(fp, dtype=float) for fp in files[:k]]
    L = min(len(x) for x in xs)
    X = np.stack([x[:L] for x in xs], axis=0)  # (K, T)
    return X, files[:k]

def bandpass(x, fs, lo, hi, order=3):
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype='band')
    return filtfilt(b, a, x, axis=-1)

def inst_phase(x):
    return np.angle(hilbert(x, axis=-1))

def plv(phase1, phase2):
    # phase1, phase2: (..., T)
    return np.abs(np.mean(np.exp(1j*(phase1 - phase2)), axis=-1))

def sliding_windows(n, w, st):
    for s in range(0, n - w + 1, st):
        yield s, s + w

def sliding_plv_crossfreq(x, fs, band_lo, band_hi, win_s=3.0, step_s=0.5):
    """
    Cross-frequency PLV within a single channel: phase(band_lo) vs phase(band_hi)
    """
    n = x.shape[-1]
    w, st = int(win_s*fs), int(step_s*fs)
    a = bandpass(x, fs, *band_lo); pa = inst_phase(a)
    b = bandpass(x, fs, *band_hi); pb = inst_phase(b)
    T, V = [], []
    for s, e in sliding_windows(n, w, st):
        V.append(plv(pa[..., s:e], pb[..., s:e]))
        T.append(s/fs)
    return np.array(T), np.array(V)

def sliding_mean_pairwise_plv(X, fs, band, win_s=3.0, step_s=0.5):
    """
    Within-band across-channel synchrony: mean pairwise PLV over all channel pairs.
    X: (K, T)
    """
    K, n = X.shape
    w, st = int(win_s*fs), int(step_s*fs)
    Xb = bandpass(X, fs, *band)
    Pb = inst_phase(Xb)
    pairs = list(combinations(range(K), 2))
    T, M = [], []
    for s, e in sliding_windows(n, w, st):
        vals = [plv(Pb[i, s:e], Pb[j, s:e]) for i, j in pairs]
        M.append(np.mean(vals))
        T.append(s/fs)
    return np.array(T), np.array(M)

def plot_set_summary(set_key, set_label, X, bands_to_show=(ALPHA, BETA)):
    """
    For one Bonn set:
      - plot bandpassed signals for K channels (alpha & beta overlay),
      - sliding cross-frequency PLV (alpha<->beta) for a representative channel,
      - sliding mean across-channel PLV in alpha band.
    """
    K, T = X.shape
    t = np.arange(T)/FS
    rep = 0  # representative channel index

    # Prepare bandpassed versions for visualization
    Xa = bandpass(X, FS, *ALPHA)
    Xb = bandpass(X, FS, *BETA)

    # Sliding cross-frequency PLV (within rep channel)
    t_cf, v_cf = sliding_plv_crossfreq(X[rep], FS, ALPHA, BETA, WIN_S, STEP_S)
    # Sliding across-channel PLV (alpha)
    t_net, v_net = sliding_mean_pairwise_plv(X, FS, ALPHA, WIN_S, STEP_S)

    # ---- FIGURE ----
    fig = plt.figure(figsize=(13, 7))
    fig.suptitle(f"{set_key} — {set_label}", fontsize=14)

    # A) Bandpassed signals (alpha and beta overlays)
    ax1 = plt.subplot2grid((2, 3), (0, 0), colspan=2)
    offset = 3*np.std(X)
    for k in range(K):
        ax1.plot(t, Xa[k] + k*offset, lw=0.8, label=None, alpha=0.9)     # alpha
        ax1.plot(t, Xb[k] + k*offset, lw=0.6, label=None, alpha=0.6)     # beta
    ax1.set_title("Bandpassed signals — α (bold) & β (thin) stacked")
    ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Channel offset")
    ax1.set_xlim(t[0], t[-1])

    # B) Cross-frequency PLV time series (rep channel)
    ax2 = plt.subplot2grid((2, 3), (0, 2))
    ax2.plot(t_cf, v_cf, lw=1.4)
    ax2.set_ylim(0, 1)
    ax2.set_title("Sliding PLV (α 8–13 ↔ β 13–30) — rep ch")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("PLV")

    # C) Across-channel synchrony in α band
    ax3 = plt.subplot2grid((2, 3), (1, 0), colspan=3)
    ax3.plot(t_net, v_net, lw=1.4)
    ax3.set_ylim(0, 1)
    ax3.set_title("Sliding mean pairwise PLV in α band (network synchrony)")
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel("Mean PLV (α across channels)")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()

    # Quick console summary
    print(f"{set_key} ({set_label}) — mean(α↔β PLV rep ch)={np.nanmean(v_cf):.3f}, "
          f"max={np.nanmax(v_cf):.3f}; mean(α across-channel)={np.nanmean(v_net):.3f}")

# -----------------------------
# Run for all sets
# -----------------------------
for key, label in SETS.items():
    folder = Path(DATA_ROOT) / key
    X, _files = load_segments_as_channels(folder, K_CHANNELS)
    plot_set_summary(key, label, X)

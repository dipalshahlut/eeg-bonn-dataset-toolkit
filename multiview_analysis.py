# -*- coding: utf-8 -*-
"""
===============================================================================
Title: EEG seizure analysis & synchrony study toolkit - Bonn dataset
Author: Dipal Shah
File: multiview_analysis.py
===============================================================================
Multi-Panel EEG Analysis — Bonn Dataset

What it does
------------
- Loads K EEG segments from one Bonn subset (Z/O/N/F/S) as pseudo-channels.
- Computes and visualizes multiple signal views:
  1) Raw stacked traces across channels.
  2) Sliding PLV (α↔β) for a representative channel.
  3) Sliding mean |Pearson r| across all channel pairs.
  4) Connectivity matrices:
       • α-band PLV
       • β-band PLV
       • Broadband Pearson r
  5) PAC comodulogram (phase–amplitude coupling via Tort MI) for one channel.
  6) STFT spectrograms for up to 6 channels.
- Produces a single multi-panel figure summarizing oscillatory dynamics,
  synchrony, and cross-frequency coupling for the chosen set.

Inputs
------
- DATA_ROOT: path containing subfolders Z/, O/, N/, F/, S/ with .txt EEG files.
- SET_LETTER: one of {"Z","O","N","F","S"} to choose dataset subset.
- K_CHANNELS: number of files to stack as pseudo-channels (default 8).
- FS: sampling frequency (173.61 Hz).
- WIN_S, STEP_S: sliding window duration and step (seconds).
- PHASE_GRID, AMP_GRID: frequency grids for PAC analysis.

Outputs
-------
- Interactive Matplotlib figure (multi-view EEG panel).
- Console summary:
    Loaded channels and mean/max PLV, Pearson r statistics.

Usage
-----
    python multiview_analysis.py
  (Adjust SET_LETTER and DATA_ROOT as needed.)

Notes
-----
- Integrates multiple signal features: temporal, spectral, and connectivity views.
- Useful for qualitative comparison of seizure vs non-seizure dynamics.
- Extend with saving commands (e.g., plt.savefig()) for figure export.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt, hilbert, stft, windows
from itertools import combinations
import matplotlib as mpl

# --------------------------
# User config
# --------------------------
DATA_ROOT = "data/unzipped"   # <-- change to folder that contains Z/ O/ N/ F/ S/
SET_LETTER = "S"              # "S" for ictal, try "Z" for normal
K_CHANNELS = 8                # how many segments to stack as pseudo-channels
FS = 173.61                   # Bonn sampling rate
DURATION_S = 23.6             # typical length (seconds) of Bonn segments

# Frequency bands
ALPHA = (8, 13)
BETA  = (13, 30)

# Sliding window params
WIN_S  = 3.0
STEP_S = 0.5

# PAC grids
PHASE_GRID = [(f, f+4)  for f in range(4, 33, 2)]   # 4–32 Hz, 2-Hz step, 4-Hz width
AMP_GRID   = [(f, f+10) for f in range(30, 61, 5)]  # 30–60 Hz, 5-Hz step, 10-Hz width

# --------------------------
# Helpers
# --------------------------
def list_bonn_files(folder):
    p = Path(folder)
    files = sorted(list(p.glob("*.txt")) + list(p.glob("*.TXT")))
    if not files:
        raise FileNotFoundError(f"No .txt/.TXT files found in {folder}")
    return files

def load_segments_as_channels(folder, k):
    files = list_bonn_files(folder)
    k = min(k, len(files))
    xs = [np.loadtxt(fp, dtype=float) for fp in files[:k]]
    # Align to the shortest length so we can stack
    L = min(len(x) for x in xs)
    xs = np.stack([x[:L] for x in xs], axis=0)  # shape: (K, L)
    return xs, files[:k]

def bandpass(x, fs, lo, hi, order=3):
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype='band')
    # x can be 1D or 2D (channels x time); apply along last axis
    return filtfilt(b, a, x, axis=-1)

def inst_phase(x):
    return np.angle(hilbert(x, axis=-1))

def plv(phase1, phase2):
    # phase arrays shape (..., T). Returns scalar PLV across time
    z = np.exp(1j*(phase1 - phase2))
    return np.abs(np.mean(z, axis=-1))

def sliding_windows(n, w, st):
    for s in range(0, n - w + 1, st):
        yield s, s + w

def sliding_plv_alpha_beta(x, fs, win_s=3.0, step_s=0.5):
    # x: 1D array (single channel)
    n = x.shape[-1]
    w = int(win_s*fs); st = int(step_s*fs)
    a = bandpass(x, fs, *ALPHA); pa = inst_phase(a)
    b = bandpass(x, fs, *BETA);  pb = inst_phase(b)
    T, V = [], []
    for s, e in sliding_windows(n, w, st):
        V.append(plv(pa[..., s:e], pb[..., s:e]))
        T.append(s/fs)
    return np.array(T), np.array(V)

def sliding_pearson(x, fs, win_s=3.0, step_s=0.5):
    # For a single channel x, return sliding |r| of x vs x (trivial). We will use multi-channel below.
    n = x.shape[-1]
    w = int(win_s*fs); st = int(step_s*fs)
    T, V = [], []
    for s, e in sliding_windows(n, w, st):
        seg = x[..., s:e]
        V.append(np.corrcoef(seg)[0,0])  # trivial = 1.0
        T.append(s/fs)
    return np.array(T), np.array(V)

def sliding_pairwise_pearson(X, fs, win_s=3.0, step_s=0.5):
    # X: (K, T). Return mean absolute pairwise r over time
    K, n = X.shape
    w = int(win_s*fs); st = int(step_s*fs)
    T, Rm = [], []
    pairs = list(combinations(range(K), 2))
    for s, e in sliding_windows(n, w, st):
        seg = X[:, s:e]  # (K, w)
        rs = []
        for i, j in pairs:
            r = np.corrcoef(seg[i], seg[j])[0,1]
            if np.isfinite(r): rs.append(abs(r))
        Rm.append(np.mean(rs) if rs else np.nan)
        T.append(s/fs)
    return np.array(T), np.array(Rm)

def alpha_beta_plv_connectivity(X, fs, band):
    # Pairwise PLV across channels within a band
    Xb = bandpass(X, fs, *band)
    Pb = inst_phase(Xb)  # (K, T)
    K = X.shape[0]
    C = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if i == j:
                C[i, j] = 1.0
            else:
                C[i, j] = plv(Pb[i], Pb[j])
    return C

def pac_tort_mi(x, fs, phase_band, amp_band, nbins=18):
    xl = bandpass(x, fs, *phase_band); ph = inst_phase(xl)
    xh = bandpass(x, fs, *amp_band);  amp = np.abs(hilbert(xh))
    edges = np.linspace(-np.pi, np.pi, nbins+1)
    idx = np.digitize(ph, edges) - 1
    mean_amp = np.array([amp[idx==k].mean() if np.any(idx==k) else 0.0 for k in range(nbins)])
    P = mean_amp / (mean_amp.sum() + 1e-12)
    U = np.full(nbins, 1/nbins)
    kl = np.sum(P * np.log((P + 1e-12) / U))
    return kl / np.log(nbins)

def pac_comodulogram(x, fs, phase_grid, amp_grid):
    MI = np.zeros((len(phase_grid), len(amp_grid)))
    for i, pb in enumerate(phase_grid):
        for j, ab in enumerate(amp_grid):
            MI[i, j] = pac_tort_mi(x, fs, pb, ab)
    return MI

# --------------------------
# Load data as pseudo-channels
# --------------------------
folder = Path(DATA_ROOT) / SET_LETTER
X, used_files = load_segments_as_channels(folder, K_CHANNELS)  # X: (K, T)
K, T = X.shape
t = np.arange(T) / FS

# Representative channel for single-channel metrics
ix_rep = 0
x_rep = X[ix_rep]

# --------------------------
# Build figure with GridSpec
# --------------------------
mpl.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

fig = plt.figure(figsize=(14, 10))
gs  = fig.add_gridspec(3, 4, height_ratios=[1.3, 1.1, 1.2], hspace=0.35, wspace=0.35)

# A: raw stacked traces
axA = fig.add_subplot(gs[0, 0:2])
offset = 3*np.std(X)  # vertical spacing
for k in range(K):
    axA.plot(t, X[k] + k*offset, lw=0.7)
axA.set_title(f"{SET_LETTER} set — Stacked raw traces (K={K})")
axA.set_xlabel("Time (s)")
axA.set_ylabel("Ch offset")
axA.set_xlim(t[0], t[-1])

# B: sliding PLV alpha<->beta (rep channel)
t_plv, v_plv = sliding_plv_alpha_beta(x_rep, FS, WIN_S, STEP_S)
axB = fig.add_subplot(gs[0, 2])
axB.plot(t_plv, v_plv, lw=1.2)
axB.set_ylim(0, 1)
axB.set_title("Sliding PLV (α 8–13 ↔ β 13–30) — rep ch")
axB.set_xlabel("Time (s)")
axB.set_ylabel("PLV")

# C: sliding mean |r| across channels
t_r, v_r = sliding_pairwise_pearson(X, FS, WIN_S, STEP_S)
axC = fig.add_subplot(gs[0, 3])
axC.plot(t_r, v_r, lw=1.2)
axC.set_ylim(0, 1)
axC.set_title("Sliding mean |Pearson r| (all pairs)")
axC.set_xlabel("Time (s)")
axC.set_ylabel("|r|")

# D/E/F: connectivity matrices (alpha-PLV, beta-PLV, broadband r)
C_alpha = alpha_beta_plv_connectivity(X, FS, ALPHA)
C_beta  = alpha_beta_plv_connectivity(X, FS, BETA)

# broadband Pearson r
R = np.corrcoef(X)  # (K, K)

axD = fig.add_subplot(gs[1, 0])
imD = axD.imshow(C_alpha, vmin=0, vmax=1, cmap="viridis")
axD.set_title("α-band PLV connectivity")
axD.set_xlabel("Channel"); axD.set_ylabel("Channel")
fig.colorbar(imD, ax=axD, fraction=0.046, pad=0.04)

axE = fig.add_subplot(gs[1, 1])
imE = axE.imshow(C_beta, vmin=0, vmax=1, cmap="viridis")
axE.set_title("β-band PLV connectivity")
axE.set_xlabel("Channel"); axE.set_ylabel("Channel")
fig.colorbar(imE, ax=axE, fraction=0.046, pad=0.04)

axF = fig.add_subplot(gs[1, 2])
imF = axF.imshow(R, vmin=-1, vmax=1, cmap="coolwarm")
axF.set_title("Broadband Pearson r")
axF.set_xlabel("Channel"); axF.set_ylabel("Channel")
fig.colorbar(imF, ax=axF, fraction=0.046, pad=0.04)

# G: PAC comodulogram (rep channel)
MI = pac_comodulogram(x_rep, FS, PHASE_GRID, AMP_GRID)
axG = fig.add_subplot(gs[1, 3])
imG = axG.imshow(MI, origin="lower", aspect="auto", cmap="magma")
axG.set_title("PAC comodulogram (rep ch)\nphase (rows) vs amplitude (cols)")
axG.set_yticks(range(len(PHASE_GRID)))
axG.set_yticklabels([f"{a}-{b}" for a,b in PHASE_GRID], fontsize=8)
axG.set_xticks(range(len(AMP_GRID)))
axG.set_xticklabels([f"{a}-{b}" for a,b in AMP_GRID], rotation=45, ha="right", fontsize=8)
fig.colorbar(imG, ax=axG, fraction=0.046, pad=0.04, label="Tort MI")

# H: STFT per channel (first 6 channels or as many as fit)
max_stft = min(6, K)
for i in range(max_stft):
    ax = fig.add_subplot(gs[2, i if i < 4 else (i-4)])
    f, tt, Zxx = stft(X[i], fs=FS, window=windows.hann(256),
                      nperseg=256, noverlap=192, nfft=512, boundary=None)
    im = ax.pcolormesh(tt, f, np.abs(Zxx), shading="auto", cmap="viridis")
    ax.set_ylim(0, 60)  # focus on <60 Hz
    ax.set_title(f"STFT Ch {i+1}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Freq (Hz)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# If we have fewer than 6 channels, fill remaining slots with nothing
fig.suptitle(f"Bonn {SET_LETTER} multi-view analysis", fontsize=14, y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# --------------------------
# Quick textual cues in console
# --------------------------
print(f"Loaded {K} segments from {folder}")
for k, fp in enumerate(used_files[:K]):
    print(f"Ch{k+1}: {fp.name}")
print(f"\nSliding PLV α↔β (rep ch): mean={np.nanmean(v_plv):.3f}, max={np.nanmax(v_plv):.3f}")
print(f"Sliding mean |r| (all pairs): mean={np.nanmean(v_r):.3f}, max={np.nanmax(v_r):.3f}")

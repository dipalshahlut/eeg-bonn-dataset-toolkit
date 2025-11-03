# -*- coding: utf-8 -*-
"""
===============================================================================
Title: EEG seizure analysis & synchrony study toolkit - Bonn dataset
Author: Dipal Shah
File: RestingPre-ictal.py
===============================================================================
Resting vs Pre-ictal (Interictal Proxy) vs Seizure Visualization — Bonn EEG

What it does
------------
- Selects representative EEG files for:
    Z: Resting (eyes open)
    N: Interictal (proxy for pre-ictal)
    S: Seizure (ictal)
- Bandpass-filters, normalizes, and extracts short 5-s windows from each signal.
- Derives PY-like spikes:
    • Filters 30–45 Hz → computes envelope → adaptive threshold → detects peaks.
- Plots two-row, three-column figure:
    Row 1: filtered LFPs (Rest, Pre-ictal, Seizure)
    Row 2: binary spike rasters (“PY” events) aligned in time.
- Saves figure as `bonn_rest_preictal_seizure.png`.

Inputs
------
- Folder `data/unzipped/` containing subfolders `Z/`, `N/`, `S/` with `.txt` EEG files.
- Parameters:
    FS = 173.61 Hz
    WIN_S = 5 s window
    START_FRAC = 0.35 (window start position)
- Automatically picks one `.txt` per class.

Outputs
-------
- Figure comparing LFPs and PY-spike rasters across states.
- Console print of chosen file names.
- PNG saved in current directory.

Usage
-----
    python RestingPre-ictal.py

Notes
-----
- Interictal (N) is used as a proxy for pre-ictal since Bonn has no labeled pre-ictal data.
- Useful for illustrating transition from resting to seizure dynamics.
"""
import numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt, hilbert, find_peaks

# --------- Config ---------
ROOT = Path("data/unzipped")  # contains Z/, O/, N/, F/, S/
FS = 173.61                   # Hz
WIN_S = 5.0                   # seconds to show in each panel
START_FRAC = 0.35             # pick a window starting around 35% into the file

# --------- Helpers ---------
def bandpass(x, fs, lo, hi, order=4):
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype="band")
    return filtfilt(b, a, x)

def load_txt_anycase(p: Path):
    # robust loader for .txt or .TXT
    return np.loadtxt(str(p), dtype=float).ravel()

def pick_one_file(folder_letter: str):
    # returns first txt-like file in folder (case-insensitive)
    for f in (ROOT/folder_letter).rglob("*"):
        if f.is_file() and f.suffix.lower()==".txt":
            return f
    raise FileNotFoundError(f"No .txt found under {ROOT/folder_letter}")

def preprocess_LFP(x):
    x = x - x.mean()
    x = bandpass(x, FS, 0.5, 45)
    x = x / (x.std() + 1e-12)
    return x

def derive_PY_spikes(x):
    """
    Approximate 'PY' as high-frequency events:
    band 30–45 Hz -> rectified Hilbert envelope -> peak pick.
    Returns a binary spike train (same length as x).
    """
    hf = bandpass(x, FS, 30, 45)
    env = np.abs(hilbert(hf))
    # adaptive threshold: mean + 2*std
    thr = env.mean() + 2.0*env.std()
    peaks, _ = find_peaks(env, height=thr, distance=int(0.03*FS))  # min 30 ms apart
    spikes = np.zeros_like(x)
    spikes[peaks] = 1.0
    return spikes

def take_window(x, fs=FS, win_s=WIN_S, start_frac=START_FRAC):
    n = len(x)
    w = int(win_s*fs)
    start = max(0, min(int(n*start_frac), n - w))
    return x[start:start+w], start/fs

# --------- Pick representative files ---------
rest_p  = pick_one_file("Z")      # Resting (eyes open)
pre_p   = pick_one_file("N")      # Interictal (proxy for pre-ictal)
seiz_p  = pick_one_file("S")      # Ictal (seizure)

print("Using:", rest_p.name, pre_p.name, seiz_p.name)

# --------- Load & preprocess ---------
rest = preprocess_LFP(load_txt_anycase(rest_p))
pre  = preprocess_LFP(load_txt_anycase(pre_p))
seiz = preprocess_LFP(load_txt_anycase(seiz_p))

# windows
rest_w, rest_t0 = take_window(rest)
pre_w,  pre_t0  = take_window(pre)
seiz_w, seiz_t0 = take_window(seiz)

# derive PY spike trains for each
rest_py = derive_PY_spikes(rest_w)
pre_py  = derive_PY_spikes(pre_w)
seiz_py = derive_PY_spikes(seiz_w)

# time axes
tR = np.arange(len(rest_w))/FS + rest_t0
tP = np.arange(len(pre_w))/FS  + pre_t0
tS = np.arange(len(seiz_w))/FS + seiz_t0

# --------- Plot: 2 rows (LFP & PY) × 3 columns ---------
fig, axes = plt.subplots(2, 3, figsize=(12, 4), sharex=False, sharey=False)

# Top row = "LFP"
axes[0,0].plot(tR, rest_w)
axes[0,0].set_title("Resting state (Z)")
axes[0,0].set_ylabel("LFP (z)")

axes[0,1].plot(tP, pre_w)
axes[0,1].set_title("Pre-ictal discharges (N)*")

axes[0,2].plot(tS, seiz_w)
axes[0,2].set_title("Seizure (S)")

# Bottom row = "PY spikes" raster (draw as vertical ticks)
def plot_spike_raster(ax, t, spikes, y0=0.0, y1=1.0):
    idx = np.flatnonzero(spikes>0)
    for i in idx:
        ax.vlines(t[i], y0, y1)
    ax.set_ylim(y0, y1)
    ax.set_yticks([])
    ax.set_ylabel("PY")

plot_spike_raster(axes[1,0], tR, rest_py)
plot_spike_raster(axes[1,1], tP, pre_py)
plot_spike_raster(axes[1,2], tS, seiz_py)

for ax in axes[1,:]:
    ax.set_xlabel("Time (s)")

fig.suptitle("Bonn EEG (single-channel): LFP & PY-like spikes across states\n"
             "*Interictal used as pre-ictal proxy (Bonn has no labeled pre-ictal)", y=1.05)
fig.tight_layout()
plt.show()

# optional: save
fig.savefig("bonn_rest_preictal_seizure.png", dpi=200, bbox_inches="tight")

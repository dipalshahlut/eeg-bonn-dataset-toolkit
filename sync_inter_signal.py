# -*- coding: utf-8 -*-
"""
===============================================================================
Title: EEG seizure analysis & synchrony study toolkit - Bonn dataset
Author: Dipal Shah
File: sync_inter_signal.py
===============================================================================
Inter-Signal Synchrony Metrics (EEG Pair Analysis)

What it does
------------
- Loads two EEG signals (e.g., from the same or related recording session).
- Bandpass-filters both signals (default: α 8–13 Hz).
- Computes multiple synchrony measures:
  1) Phase-Locking Value (PLV) – phase alignment strength.
  2) Magnitude-Squared Coherence (MSC) – frequency-domain linear correlation.
  3) Imaginary Coherence (iCoh) – phase-lag-only connectivity (reduces volume conduction bias).
  4) Mutual Information (MI) – nonlinear dependency between broadband signals.
- Prints all metrics to console for quick comparison.

Inputs
------
- `sig1.txt`, `sig2.txt`: single-column EEG signal text files.
- `fs`: sampling rate (default = 173.61 Hz).
- `lo`, `hi`: lower/upper cutoff frequencies for analysis band (default = 8–13 Hz).

Outputs
-------
- Console printout, e.g.:
    PLV (alpha 8-13 Hz): 0.412
    Mutual Information (broadband): 0.276
    Mean Magnitude-Squared Coherence (alpha): 0.523
    Mean Imaginary Coherence (alpha): 0.184

Usage
-----
python sync_inter_signal.py
  (Ensure `sig1.txt` and `sig2.txt` exist in the same directory.)

Notes
-----
- PLV ∈ [0, 1]; higher = stronger phase synchrony.

"""
import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch, csd
from sklearn.metrics import mutual_info_score

def bandpass(x, fs, lo, hi, order=4):
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype='bandpass')
    return filtfilt(b, a, x)

def inst_phase(x):
    return np.angle(hilbert(x))

def plv(phase1, phase2):
    dphi = np.unwrap(phase1 - phase2)
    return np.abs(np.mean(np.exp(1j*dphi)))

def mscoh(x, y, fs, nperseg=1024):
    f, Pxy = csd(x, y, fs=fs, nperseg=nperseg)
    f, Pxx = welch(x, fs=fs, nperseg=nperseg)
    _, Pyy = welch(y, fs=fs, nperseg=nperseg)
    Cxy = np.abs(Pxy)**2 / (Pxx * Pyy)
    return f, Cxy

def imag_coh(x, y, fs, nperseg=1024):
    f, Pxy = csd(x, y, fs=fs, nperseg=nperseg)
    f, Pxx = welch(x, fs=fs, nperseg=nperseg)
    _, Pyy = welch(y, fs=fs, nperseg=nperseg)
    coh_complex = Pxy / np.sqrt(Pxx * Pyy)
    return f, np.abs(np.imag(coh_complex))

def mutual_information(x, y, bins=64):
    # discretize to bins, then MI
    x_b = np.digitize(x, np.histogram_bin_edges(x, bins=bins))
    y_b = np.digitize(y, np.histogram_bin_edges(y, bins=bins))
    return mutual_info_score(x_b, y_b)

if __name__ == "__main__":
    # ----- INPUTS -----
    fs = 173.61  # Bonn default; change to your dataset’s fs
    # Replace with your two simultaneously recorded signals:
    # Example: if you have two Bonn segments recorded at the same time (rare),
    # or use CHB-MIT channels loaded elsewhere.
    sig1 = np.loadtxt("sig1.txt")  # 1-D array
    sig2 = np.loadtxt("sig2.txt")  # 1-D array

    # ----- PREPROCESS (band of interest) -----
    lo, hi = 8.0, 13.0   # alpha band example
    x = bandpass(sig1, fs, lo, hi)
    y = bandpass(sig2, fs, lo, hi)

    # ----- PHASE LOCKING VALUE -----
    ph1, ph2 = inst_phase(x), inst_phase(y)
    plv_alpha = plv(ph1, ph2)

    # ----- COHERENCE & IMAG COHERENCE -----
    f, Cxy = mscoh(x, y, fs)
    f_im, iCoh = imag_coh(x, y, fs)

    # ----- MUTUAL INFORMATION (broadband) -----
    mi = mutual_information(sig1, sig2)

    # ----- REPORT -----
    print(f"PLV (alpha {lo}-{hi} Hz): {plv_alpha:.3f}")
    print(f"Mutual Information (broadband): {mi:.3f}")
    # Example: average coherence in alpha
    alpha_idx = (f >= lo) & (f <= hi)
    print(f"Mean Magnitude-Squared Coherence (alpha): {np.mean(Cxy[alpha_idx]):.3f}")
    print(f"Mean Imaginary Coherence (alpha): {np.mean(iCoh[alpha_idx]):.3f}")

# -*- coding: utf-8 -*-
"""
===============================================================================
Title: EEG seizure analysis & synchrony study toolkit - Bonn dataset
Author: Dipal Shah
File: sync_within_signal_crossfreq.py
===============================================================================
Cross-Frequency Synchrony within a Single EEG Signal (Bonn EEG)

What it does
------------
- Loads one EEG segment (e.g., from Bonn dataset, 173.61 Hz).
- Bandpass-filters it into α (8–13 Hz) and β (13–30 Hz) bands.
- Computes instantaneous phase for both bands (Hilbert transform).
- Calculates the phase-locking value (PLV) between α and β phases,
  quantifying cross-frequency coupling strength within that signal.

Inputs
------
- 'bonn_segment.txt': single-column EEG data file.
- fs: sampling frequency (default = 173.61 Hz).
- Band definitions: α (8–13 Hz), β (13–30 Hz).

Outputs
-------
- Console printout of the cross-frequency PLV value, e.g.:
    Cross-frequency PLV (alpha phase vs beta phase): 0.352

Usage
-----
python sync_within_signal_crossfreq.py

Notes
-----
- PLV ∈ [0, 1]; higher values → stronger α–β phase coupling.
- Extend for other bands or windowed PLV analysis if needed.
"""
import numpy as np
from scipy.signal import butter, filtfilt, hilbert

def bandpass(x, fs, lo, hi, order=4):
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype='bandpass')
    return filtfilt(b, a, x)

def inst_phase(x):
    return np.angle(hilbert(x))

def plv(phase1, phase2):
    dphi = np.unwrap(phase1 - phase2)
    return np.abs(np.mean(np.exp(1j*dphi)))

if __name__ == "__main__":
    fs = 173.61
    x = np.loadtxt("bonn_segment.txt")  # one of A–E files converted to .txt

    # Example: alpha-vs-beta phase synchrony
    alpha = bandpass(x, fs, 8, 13)
    beta  = bandpass(x, fs, 13, 30)

    ph_a = inst_phase(alpha)
    ph_b = inst_phase(beta)
    plv_ab = plv(ph_a, ph_b)

    print(f"Cross-frequency PLV (alpha phase vs beta phase): {plv_ab:.3f}")

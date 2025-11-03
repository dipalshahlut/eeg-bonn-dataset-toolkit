# EEG-BONN-DATASET-TOOLKIT
# EEG seizure analysis & synchrony study toolkit 

A comprehensive, open-source toolkit for exploring, visualizing, and modeling EEG signals using the **Bonn EEG dataset**.  
It combines classical signal processing, synchrony analysis, and explainable machine learning (GAM, SHAP, occlusion) in one place.

---

## Overview

This repository provides a reproducible, end-to-end pipeline for EEG seizure analysis:

- **Signal-Level Exploration:** Previews EEG segments, amplitude distributions, and stationarity.
- **Feature Engineering:** Extracts α/β band power, variance, entropy, and statistical measures.
- **Synchrony Analysis:** Computes PLV, coherence, imaginary coherence, and cross-frequency coupling.
- **Modeling & Explainability:** Builds logistic, GAM, and SHAP-based interpretable classifiers.
- **Visualization:** Multi-panel EEG plots showing connectivity, STFT, PAC, and temporal importance.

---

## Repository Structure

```
EEG-BONN-DATASET-TOOLKIT/
│
├── data/                             # Place Bonn EEG dataset here
│   └── unzipped/
│       ├── Z/ O/ N/ F/ S/            # .txt EEG files for each subset
│
├── EEGdata.ipynb                     # Data loading and sanity checks
├── InitialStudy.ipynb                # Exploratory plots & statistics
├── Signal_Level_Exploration_BonnEEG.ipynb  # Detailed signal-level exploration
├── FeatEng.ipynb                     # Feature extraction (α/β power, variance, entropy)
├── LogisticGAM.ipynb                 # Explainable Logistic GAM model
│
├── ModelAgnostic.py                  # ML classifier + SHAP + occlusion
├── multiview_analysis.py             # Multi-panel EEG visualization (PLV, STFT, PAC)
├── sync_inter_signal.py              # Between-signal synchrony metrics (PLV, coherence, MI)
├── sync_within_signal_crossfreq.py   # Within-signal cross-frequency PLV (α↔β)
├── RestingPre-ictal.py               # LFP & PY-spike comparison: Resting vs Pre-ictal vs Seizure
├── SynchNSeizure.py                  # Legacy version (multi-set synchrony view)
│
├── requirements.txt
├── .gitignore
└── __init__.py
```

---

## Dataset

The **Bonn EEG dataset** is publicly available and contains five subsets:

| Subset | Description | Label |
|--------|--------------|-------|
| Z | Normal (eyes open) | Non-seizure |
| O | Normal (eyes closed) | Non-seizure |
| N | Interictal (epileptogenic region) | Non-seizure / pre-ictal proxy |
| F | Interictal (opposite hemisphere) | Non-seizure |
| S | Ictal (seizure activity) | Seizure |

Each file is a single-channel EEG recording sampled at **173.61 Hz** and 23.6 s long.

---
## Data Setup

1. Download data from:
https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi
2. Create folders:
   ```bash
   mkdir -p data/unzipped/{Z,O,N,F,S}
   ```
3. Place the dataset `.txt` segments into the corresponding subfolders.
4. Verify a quick run:
   ```bash
   python src/cli/multiview_analysis.py --root data/unzipped --set S --k 8
   ```

### Prerequisites
- Python 3.8+  
- Required Python packages (see `requirements.txt`)  
### Installation
The toolkit is lightweight and CPU-friendly.
```bash
# Clone or download the project
git clone <repository-url>
cd repository-name
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Starts

### Data Exploration
```bash
jupyter notebook EEGdata.ipynb
```
Preview signals, amplitudes, and sampling consistency.

### Feature Engineering
```bash
jupyter notebook FeatEng.ipynb
```
Generates α/β power, variance, and entropy per window.

### Multi-View Visualization
```bash
python multiview_analysis.py
```
Shows stacked EEG, sliding PLV, connectivity matrices, PAC, and STFT views.

### Seizure Classification (Explainable Model)
```bash
python ModelAgnostic.py
```
Trains a logistic classifier and optionally performs SHAP or occlusion importance analysis.

### Resting vs Pre-ictal vs Seizure Comparison
```bash
python RestingPre-ictal.py
```
Generates LFP traces and PY-like spike rasters.

---

## Key Features

| Area | Methods Included |
|------|------------------|
| **Signal Analysis** | Bandpass, Hilbert, FFT, STFT, PAC (Tort MI) |
| **Synchrony Metrics** | PLV, Coherence, Imaginary Coherence, Mutual Information |
| **Feature Extraction** | α/β power, Variance, Abs-mean, Spectral Entropy |
| **Modeling** | Logistic Regression, Generalized Additive Model (GAM) |
| **Explainability** | SHAP, Occlusion, Temporal Importance |
| **Visualization** | Multi-panel PLV, Connectivity, STFT, PAC, Spike Raster |

---

## Example Outputs

- Sliding PLV (α↔β) time series  
- PLV/Coherence matrices  
- PAC comodulogram  
- ROC curves and confusion matrices  
- Temporal SHAP and occlusion curves  
- LFP + PY spike rasters

---

## License

MIT License
Copyright (c) 2025 [Dipal Shah]
Free for research, teaching, and non-commercial use.

### Acknowledgements
This project is build upon:
- Bonn EEG time series dataset. The dataset was first published in below article
Andrzejak RG, Lehnertz K, Rieke C, Mormann F, David P, Elger CE (2001) Indications of nonlinear deterministic and finite dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state, Phys. Rev. E, 64, 061907.

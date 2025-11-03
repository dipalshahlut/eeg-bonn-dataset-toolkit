# -*- coding: utf-8 -*-
"""
===============================================================================
Title: EEG seizure analysis & synchrony study toolkit - Bonn dataset
Author: Dipal Shah
File: ModelAgnostic.py
===============================================================================
Model-Agnostic EEG Classification & Explainability — Bonn Dataset

What it does
------------
- Builds seizure vs. non-seizure classifiers using handcrafted EEG window features.
- Extracts per-window and per-file features:
    α-band power, β-band power, variance, absolute mean, spectral entropy.
- Trains a Logistic Regression model to classify seizure (S) vs non-seizure (Z/O).
- Evaluates performance at:
    1) Window-level (each 1s–3s segment)
    2) File-level (average probability per recording)
- Optionally applies:
    • SHAP analysis — temporal feature importance across windows.
    • Occlusion test — recomputes seizure probability after window masking.

Inputs
------
- Folder `data/unzipped/` containing:
    Z/  → Normal (eyes open)
    O/  → Normal (eyes closed)
    S/  → Seizure
- Parameters:
    FS = 173.61 Hz
    WIN_S = 1.0 s, STEP_S = 0.5 s
    ALPHA = (8,13) Hz, BETA = (13,30) Hz
    SEED = 7

Outputs
-------
- Console:
    Window-level and file-level AUC, classification reports.
- Saved files:
    `predictions_windows.csv` — per-window probabilities.
    `predictions_files.csv` — per-file probabilities.
- Optional visualizations:
    ROC curves, confusion matrices, temporal SHAP plots, occlusion curves.

Usage
-----
    python ModelAgnostic.py

Notes
-----
- SHAP analysis is toggled via `DO_SHAP = True`.
- Extendable to additional features or models (SVM, RF, CNN, etc.).
- Forms the explainable ML core for Bonn EEG analysis.
"""
##############################   PREDICTION MODEL       ##############################
# Temporal importance on Bonn EEG (Z+O vs S) using window features + SHAP + occlusion

import os, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch, hilbert
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

# ------------------ Config ------------------
ROOT = Path("data/unzipped")      # Z/, O/, S/ subfolders here
FS = 173.61                       # Hz
WIN_S, STEP_S = 1.0, 0.5          # window length / step (sec)
ALPHA = (8, 13)
BETA  = (13, 30)
SEED = 7
PLOT = True

# ------------------ Helpers -----------------
def all_txt(pdir: Path):
    return [str(p) for p in pdir.rglob("*") if p.is_file() and p.suffix.lower()==".txt"]

def bandpass(x, fs, lo, hi, order=4):
    b,a = butter(order, [lo/(fs/2), hi/(fs/2)], btype="band")
    return filtfilt(b, a, x)

def preprocess(x):
    x = x.astype(float).ravel()
    x = x - x.mean()
    x = bandpass(x, FS, 0.5, 45)
    x = x / (x.std() + 1e-12)
    return x

def spectral_entropy(x, fs=FS, nperseg=512):
    f, Pxx = welch(x, fs=fs, nperseg=min(nperseg, len(x)))
    P = Pxx / (Pxx.sum() + 1e-12)
    H = -(P * np.log(P + 1e-12)).sum() / math.log(len(P))
    return H

def window_feats(x, win_s=WIN_S, step_s=STEP_S):
    w   = int(win_s*FS)
    st  = int(step_s*FS)
    feats, idxs = [], []
    for s in range(0, len(x)-w+1, st):
        seg = x[s:s+w]
        # time domain
        var    = float(np.var(seg))
        absmean= float(np.mean(np.abs(seg)))
        ent    = float(spectral_entropy(seg, FS))
        # bands
        a  = bandpass(seg, FS, *ALPHA); a_pow = float(np.mean(a**2))
        b  = bandpass(seg, FS, *BETA ); b_pow = float(np.mean(b**2))
        feats.append([a_pow, b_pow, var, absmean, ent])
        idxs.append((s, s+w))
    return np.array(feats), idxs

def load_sig(path):
    return preprocess(np.loadtxt(path, dtype=float))

# ------------------ Collect data ------------------
Z = all_txt(ROOT/"Z")
O = all_txt(ROOT/"O")
S = all_txt(ROOT/"S")
if len(Z)+len(O)==0 or len(S)==0:
    raise SystemExit("No files found. Check ROOT/data unzip paths.")

X_paths_neg = Z + O    # non-seizure
X_paths_pos = S        # seizure

print(f"Non-seizure files: {len(X_paths_neg)} | Seizure files: {len(X_paths_pos)}")
print("Examples:", X_paths_neg[0], "|", X_paths_pos[0])

# ------------------ Build dataset (per-file features = mean over windows) ------------------
X, y = [], []
for p in X_paths_neg:
    f, _ = window_feats(load_sig(p))
    X.append(f.mean(axis=0)); y.append(0)
for p in X_paths_pos:
    f, _ = window_feats(load_sig(p))
    X.append(f.mean(axis=0)); y.append(1)

X = np.vstack(X); y = np.array(y)
print("Feature dim:", X.shape)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
clf = LogisticRegression(max_iter=1000, n_jobs=None).fit(Xtr, ytr)
probs_te = clf.predict_proba(Xte)[:,1]
print(f"AUC (file-level): {roc_auc_score(yte, probs_te):.3f}")
print("Pred prob range (test):", float(probs_te.min()), "→", float(probs_te.max()), "std=", float(probs_te.std()))

# ------------------ Choose one seizure file for temporal importance ------------------
test_file = X_paths_pos[min(1, len(X_paths_pos)-1)]
x = load_sig(test_file)
FW, idxs = window_feats(x)     # [T_windows, 5]
tw = FW.shape[0]
print("Windows for SHAP/occlusion:", tw, "features per window:", FW.shape[1])

# sanity: model baseline prob for this file (using mean of its windows)
base_prob = float(clf.predict_proba([FW.mean(axis=0)])[:,1])
print("Baseline seizure prob for file:", base_prob)

# ------------------ SHAP over windows ------------------
# Flatten per-window features so each window contributes its own 5 dims
from sklearn.utils import shuffle
import shap

np.random.seed(SEED)

# Flatten per-window features for this file
x_feat = FW.flatten()                       # shape = [T_windows * 5]

# Build a training matrix for the SHAP model
def flat_feats(path):
    f,_ = window_feats(load_sig(path))
    return f.flatten()

neg_sample = X_paths_neg[:min(150, len(X_paths_neg))]
pos_sample = X_paths_pos[:min(150, len(X_paths_pos))]
X_flat = np.vstack([flat_feats(p) for p in (neg_sample + pos_sample)])
y_flat = np.array([0]*len(neg_sample) + [1]*len(pos_sample))

# Train a simple classifier on flattened features
clf2 = LogisticRegression(max_iter=2000, n_jobs=None).fit(X_flat, y_flat)
probs_train = clf2.predict_proba(X_flat)[:, 1]
print("SHAP model prob std:", float(probs_train.std()))

# --- wrap model to return a single output (p(class=1)) ---
def model_fn(X):
    # X will be 2D [n, n_features]
    return clf2.predict_proba(X)[:, 1]

# Background: diverse real samples
bg_idx = np.random.choice(len(X_flat), size=min(80, len(X_flat)), replace=False)
background = X_flat[bg_idx]

explainer = shap.KernelExplainer(model_fn, background)

# SHAP for THIS file (1 sample)
sh = explainer.shap_values(x_feat, nsamples=300)   # shape -> [n_features,]

# Safety: ensure 1-D vector
sh = np.asarray(sh).reshape(-1)
assert sh.size == x_feat.size, f"SHAP length {sh.size} != feature length {x_feat.size}"

# Aggregate per window (sum of 5 features per window)
nwin, nfeat_win = FW.shape
sh_per_win = sh.reshape(nwin, nfeat_win).sum(axis=1)

print("SHAP per-window stats: min", float(sh_per_win.min()),
      "max", float(sh_per_win.max()), "std", float(sh_per_win.std()))

# Plot
t = np.arange(nwin) * STEP_S
plt.figure(figsize=(10,3))
plt.plot(t, sh_per_win)
plt.axhline(0, ls='--', lw=1)
plt.xlabel("Time (s)")
plt.ylabel("SHAP importance")
plt.title("Temporal SHAP (windowed α/β power + stats → seizure prob)")
plt.tight_layout(); plt.show()

# time axis using STEP_S
t = np.arange(tw) * STEP_S

if PLOT:
    plt.figure(figsize=(10,3))
    plt.plot(t, sh_per_win)
    plt.axhline(0, ls='--', lw=1)
    plt.xlabel("Time (s)")
    plt.ylabel("SHAP importance")
    plt.title("Temporal SHAP (windowed α/β power + stats → seizure prob)")
    plt.tight_layout(); plt.show()

# ------------------ Occlusion time-importance (sanity check) ------------------
# Mask each window with noise, recompute file-level features, see Δprob
drops = []
for s,e in idxs:
    x_mask = x.copy()
    x_mask[s:e] = np.random.normal(0, 1, e-s)
    f_mask,_ = window_feats(x_mask)
    prob = float(clf.predict_proba([f_mask.mean(axis=0)])[:,1])
    drops.append(base_prob - prob)

drops = np.array(drops)
print("Occlusion Δprob stats: min", float(drops.min()), "max", float(drops.max()), "std", float(drops.std()))

if PLOT:
    plt.figure(figsize=(10,3))
    plt.plot(t, drops)
    plt.xlabel("Time (s)")
    plt.ylabel("Δ prob (importance)")
    plt.title(f"Occlusion time-importance — {Path(test_file).name}")
    plt.tight_layout(); plt.show()


#########################################################################################################################
##############################   CLASSIFICATION  MODEL       ##############################
# Bonn EEG seizure classification with window + file level metrics

import os, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch, hilbert
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, roc_curve, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from collections import defaultdict
warnings.filterwarnings("ignore")

# ------------------ Config ------------------
ROOT = Path("data/unzipped")      # Z/, O/, S/ subfolders here
FS = 173.61                       # Hz
WIN_S, STEP_S = 1.0, 0.5          # window length / step (sec)
ALPHA = (8, 13)
BETA  = (13, 30)
SEED = 7
DO_PLOTS = True
DO_SHAP  = False   # set True if you also want SHAP/occlusion at the end

# ------------------ Helpers -----------------
def all_txt(pdir: Path):
    return [str(p) for p in pdir.rglob("*") if p.is_file() and p.suffix.lower()==".txt"]

def bandpass(x, fs, lo, hi, order=4):
    b,a = butter(order, [lo/(fs/2), hi/(fs/2)], btype="band")
    return filtfilt(b, a, x)

def preprocess(x):
    x = x.astype(float).ravel()
    x = x - x.mean()
    x = bandpass(x, FS, 0.5, 45)
    x = x / (x.std() + 1e-12)
    return x

def spectral_entropy(x, fs=FS, nperseg=512):
    f, Pxx = welch(x, fs=fs, nperseg=min(nperseg, len(x)))
    P = Pxx / (Pxx.sum() + 1e-12)
    H = -(P * np.log(P + 1e-12)).sum() / math.log(len(P))
    return float(H)

def window_feats(x, win_s=WIN_S, step_s=STEP_S):
    w   = int(win_s*FS)
    st  = int(step_s*FS)
    feats, idxs = [], []
    for s in range(0, len(x)-w+1, st):
        seg = x[s:s+w]
        var     = float(np.var(seg))
        absmean = float(np.mean(np.abs(seg)))
        ent     = float(spectral_entropy(seg, FS))
        a  = bandpass(seg, FS, *ALPHA); a_pow = float(np.mean(a**2))
        b  = bandpass(seg, FS, *BETA ); b_pow = float(np.mean(b**2))
        feats.append([a_pow, b_pow, var, absmean, ent])
        idxs.append((s, s+w))
    return np.array(feats), idxs

def load_sig(path):
    return preprocess(np.loadtxt(path, dtype=float))

FEAT_NAMES = ["alpha_pow","beta_pow","var","absmean","entropy"]

# ------------------ Collect files ------------------
Z = all_txt(ROOT/"Z")
O = all_txt(ROOT/"O")
S = all_txt(ROOT/"S")
if len(Z)+len(O)==0 or len(S)==0:
    raise SystemExit("No files found. Check ROOT paths and unzip.")

neg_files = Z + O    # label 0
pos_files = S        # label 1
print(f"Non-seizure files: {len(neg_files)} | Seizure files: {len(pos_files)}")

# ------------------ Split by files (avoid leakage) ------------------
neg_tr, neg_te = train_test_split(neg_files, test_size=0.25, random_state=SEED)
pos_tr, pos_te = train_test_split(pos_files, test_size=0.25, random_state=SEED)

def featurize_files(file_list, label):
    rows = []
    for p in file_list:
        x = load_sig(p)
        FW, idxs = window_feats(x)  # [T_windows, n_feats]
        # store window-level with file id
        for i, row in enumerate(FW):
            rows.append({
                "file": Path(p).name,
                "y": label,
                "t_idx": i,                # window index
                **{FEAT_NAMES[j]: float(row[j]) for j in range(len(FEAT_NAMES))}
            })
    return pd.DataFrame(rows)

print("Featurizing windows...")
df_tr = pd.concat([featurize_files(neg_tr,0), featurize_files(pos_tr,1)], ignore_index=True)
df_te = pd.concat([featurize_files(neg_te,0), featurize_files(pos_te,1)], ignore_index=True)
print("Train windows:", df_tr.shape, "| Test windows:", df_te.shape)

# ------------------ Train window-level classifier ------------------
Xtr = df_tr[FEAT_NAMES].values
ytr = df_tr["y"].values
Xte = df_te[FEAT_NAMES].values
yte = df_te["y"].values

scaler = StandardScaler().fit(Xtr)
Xtr_s = scaler.transform(Xtr)
Xte_s = scaler.transform(Xte)

clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
clf.fit(Xtr_s, ytr)

probs_w_te = clf.predict_proba(Xte_s)[:,1]
auc_w = roc_auc_score(yte, probs_w_te)
print(f"\nWindow-level AUC: {auc_w:.3f}")

# window-level metrics
yhat_w = (probs_w_te >= 0.5).astype(int)
print("\nWindow-level classification report:")
print(classification_report(yte, yhat_w, digits=3))

# ------------------ Aggregate to file-level ------------------
# average window probabilities per file
file_probs = defaultdict(list)
file_true  = {}
for (file_id, prob, ytrue) in zip(df_te["file"], probs_w_te, yte):
    file_probs[file_id].append(prob)
    file_true[file_id] = int(ytrue)

file_ids = sorted(file_probs.keys())
p_file = np.array([np.mean(file_probs[f]) for f in file_ids])
y_file = np.array([file_true[f] for f in file_ids])

auc_f = roc_auc_score(y_file, p_file)
yhat_f = (p_file >= 0.5).astype(int)
print(f"\nFile-level AUC: {auc_f:.3f}")
print("\nFile-level classification report:")
print(classification_report(y_file, yhat_f, digits=3))

# ------------------ Save predictions ------------------
out_w = pd.DataFrame({
    "file": df_te["file"].values,
    "t_idx": df_te["t_idx"].values,
    "y_true": yte,
    "p_seizure": probs_w_te
})
out_w.to_csv("predictions_windows.csv", index=False)

out_f = pd.DataFrame({"file": file_ids, "y_true": y_file, "p_seizure": p_file})
out_f.to_csv("predictions_files.csv", index=False)
print("\nSaved: predictions_windows.csv, predictions_files.csv")

# ------------------ Plots ------------------
if DO_PLOTS:
    # ROC curves
    fpr_w, tpr_w, _ = roc_curve(yte, probs_w_te)
    fpr_f, tpr_f, _ = roc_curve(y_file, p_file)

    plt.figure(figsize=(6,5))
    plt.plot(fpr_w, tpr_w, label=f"Window ROC (AUC={auc_w:.3f})")
    plt.plot(fpr_f, tpr_f, label=f"File ROC (AUC={auc_f:.3f})")
    plt.plot([0,1],[0,1],'--',lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC — Window vs File")
    plt.legend(); plt.tight_layout(); plt.show()

    # Confusion matrices
    fig, ax = plt.subplots(1,2, figsize=(9,4))
    ConfusionMatrixDisplay(confusion_matrix(yte, yhat_w)).plot(ax=ax[0], cmap="Blues", colorbar=False)
    ax[0].set_title("Window-level Confusion")
    ConfusionMatrixDisplay(confusion_matrix(y_file, yhat_f)).plot(ax=ax[1], cmap="Blues", colorbar=False)
    ax[1].set_title("File-level Confusion")
    fig.tight_layout(); plt.show()

# ------------------ Optional: SHAP + occlusion on one seizure file ------------------
if DO_SHAP:
    # pick one test seizure file (if any)
    test_seiz_files = [f for f in file_ids if file_true[f]==1]
    if test_seiz_files:
        test_file = test_seiz_files[0]
        full_path = None
        # find full path
        for p in (ROOT/"S").rglob("*"):
            if p.is_file() and p.suffix.lower()==".txt" and p.name==test_file:
                full_path = str(p); break
        if full_path is not None:
            x = load_sig(full_path)
            FW, idxs = window_feats(x)
            # SHAP on flattened windows (small demo)
            import shap
            from sklearn.linear_model import LogisticRegression

            def flat_feats_arr(paths):
                arrs = []
                for pp in paths:
                    xx = load_sig(pp)
                    f,_ = window_feats(xx)
                    arrs.append(f.flatten())
                return np.array(arrs)

            # small background set
            bg_neg = neg_files[:min(60,len(neg_files))]
            bg_pos = pos_files[:min(60,len(pos_files))]
            X_flat = flat_feats_arr(bg_neg + bg_pos)
            y_flat = np.array([0]*len(bg_neg) + [1]*len(bg_pos))

            clf2 = LogisticRegression(max_iter=2000).fit(X_flat, y_flat)
            def model_fn(X): return clf2.predict_proba(X)[:,1]

            explainer = shap.KernelExplainer(model_fn, X_flat[np.random.choice(len(X_flat), size=min(80,len(X_flat)), replace=False)])
            x_feat = FW.flatten()
            sh = np.asarray(explainer.shap_values(x_feat, nsamples=300)).reshape(-1)
            sh_per_win = sh.reshape(FW.shape[0], FW.shape[1]).sum(axis=1)

            t = np.arange(FW.shape[0]) * STEP_S
            plt.figure(figsize=(10,3))
            plt.plot(t, sh_per_win); plt.axhline(0, ls="--", lw=1)
            plt.xlabel("Time (s)"); plt.ylabel("SHAP importance")
            plt.title(f"Temporal SHAP — {test_file}")
            plt.tight_layout(); plt.show()

            # Occlusion curve (sanity)
            base_prob = float(np.mean([clf.predict_proba(scaler.transform([row]))[:,1] for row in FW]))
            drops = []
            for s,e in idxs:
                x_mask = x.copy()
                x_mask[s:e] = np.random.normal(0, 1, e-s)
                f_mask,_ = window_feats(x_mask)
                prob = float(np.mean([clf.predict_proba(scaler.transform([row]))[:,1] for row in f_mask]))
                drops.append(base_prob - prob)
            drops = np.array(drops)
            plt.figure(figsize=(10,3))
            plt.plot(t, drops)
            plt.xlabel("Time (s)"); plt.ylabel("Δ prob (importance)")
            plt.title(f"Occlusion time-importance — {test_file}")
            plt.tight_layout(); plt.show()
        else:
            print("SHAP skipped: could not re-locate full path for", test_file)

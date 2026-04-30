#!/usr/bin/env python3
"""
model_qvc7.py  ─  Quantum Variational Circuit (7 qubits, 25 features)
======================================================================

Algorithm Explanation
---------------------
A Variational Quantum Circuit (VQC), also called a Quantum Neural Network
(QNN) or Quantum Kernel Classifier, is a hybrid classical-quantum model:

  Classical data → Quantum encoding → Parameterised circuit → Measurement
                                      ↑ Gradients flow back via parameter shift

The circuit has three conceptual parts per "block":
  1. FEATURE ENCODING  (data re-uploading)
     Classical features are embedded as rotation angles on qubits.
     Gate: RY(θ) where θ = feature value (scaled to [-π, π]).
    With 7 qubits and 25 features we need 4 blocks (7 features/block × 3 full blocks + 4 features in the last block).
     "Data re-uploading" repeats encoding at each layer so all features
     interact with the variational parameters — proven necessary for universal
     quantum classifiers (Pérez-Salinas et al., 2020).

  2. VARIATIONAL / TRAINABLE LAYER
     Each qubit receives two trainable rotation gates: RY(α) and RZ(β).
     These α, β are the model parameters optimised by the classical optimiser.
    Total trainable parameters: 7 qubits × 2 gates × 4 blocks = 56 params.

  3. ENTANGLEMENT
     A ring of CNOT gates connects qubit i → qubit (i+1) % n_qubits.
     This creates quantum entanglement — correlations between qubits that
     have no classical analogue and allow the model to learn non-linear
     feature interactions in the quantum Hilbert space.

Circuit diagram for ONE block (7 qubits):
  q0: ──RY(x₀)──RY(α₀)──RZ(β₀)──●────────────────
  q1: ──RY(x₁)──RY(α₁)──RZ(β₁)──X──●─────────────
  q2: ──RY(x₂)──RY(α₂)──RZ(β₂)──────X──●──────────
  q3: ──RY(x₃)──RY(α₃)──RZ(β₃)─────────X──●───────
  q4: ──RY(x₄)──RY(α₄)──RZ(β₄)────────────X──┐
      ←──────────────────────────────────────── CNOT ring closes here

Measurement: ⟨Z⟩ on qubit 0 → expectation value in [-1, +1]
Classification: sigmoid(⟨Z⟩) → binary cross-entropy loss

Training: Adam optimiser (classical) with parameter-shift-rule gradients
          (quantum analogue of backpropagation).

Same dataset strategy as SVM/XGBoost:
  • Patient-level 80/20 split (no leakage)
  • Undersampled majority class → balanced training set
  • Impute → Winsorise → Scale → map to [-π, π]

Output (all in results/)
  qvc7_metrics.txt
  qvc7_confusion_matrix.png
  qvc7_roc_curve.png
  qvc7_training_curve.png
  qvc7_feature_importance.png   (gradient-based)
  model_qvc7_pipeline.pkl
"""

# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, pickle, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    f1_score, roc_auc_score, roc_curve, accuracy_score,
    precision_score, recall_score,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
FEAT_CSV    = Path("/mmfs1/home/6991miam/subarna/dataset/final_dataset_50912_pleth_features.csv")
RESULTS_DIR = Path("/mmfs1/home/6991miam/subarna/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE  = 42
TEST_FRAC     = 0.20
N_QUBITS      = 7
N_FEATURES    = 25                   # all 25 PPG features
N_LAYERS      = int(np.ceil(N_FEATURES / N_QUBITS))   # 4 encoding-variational blocks
BATCH_SIZE    = 32
N_EPOCHS      = 20
LEARNING_RATE = 0.01

RUN_TS = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

FEATURE_COLS = [
    "pulse_interval_s", "systolic_phase_duration_s", "diastolic_phase_duration_s",
    "pulse_width_50pct_s", "rise_time_s", "augmentation_index",
    "systolic_amplitude", "diastolic_amplitude", "inflection_point_area",
    "total_auc", "systolic_area", "diastolic_area", "pulse_curvature",
    "vpg_v_max", "vpg_v_min",
    "apg_a_wave", "apg_b_wave", "apg_c_wave", "apg_d_wave", "aging_index",
    "heart_rate_bpm", "lf_hf_ratio", "total_power",
    "spectral_entropy", "dominant_freq_amplitude",
]

RESULT_FILES = [
    "qvc7_metrics.txt", "qvc7_confusion_matrix.png", "qvc7_roc_curve.png",
    "qvc7_training_curve.png", "qvc7_feature_importance.png",
    "model_qvc7_pipeline.pkl",
]

# ─────────────────────────────────────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────────────────────────────────────
def cleanup(results_dir):
    print("  Removing old QVC-7 result files …")
    for f in RESULT_FILES:
        p = results_dir / f
        if p.exists():
            p.unlink(); print(f"    deleted {f}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 ─ Data loading, patient split, class balancing
# ══════════════════════════════════════════════════════════════════════════════

class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each feature to [p_low, p_high] percentile bounds from training data."""
    def __init__(self, lower_pct=1.0, upper_pct=99.0):
        self.lower_pct = lower_pct; self.upper_pct = upper_pct
    def fit(self, X, y=None):
        self.lower_ = np.nanpercentile(X, self.lower_pct, axis=0)
        self.upper_ = np.nanpercentile(X, self.upper_pct, axis=0)
        return self
    def transform(self, X, y=None):
        return np.clip(X, self.lower_, self.upper_)
    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


def load_split_balance(csv_path, feature_cols):
    df = pd.read_csv(csv_path)
    df["label"] = (df["FLAG"].str.strip().str.lower() == "normal").astype(int)

    pat = (df.groupby("SUBJECT_ID")["label"]
             .agg(lambda x: int(x.mode().iloc[0]))
             .reset_index().rename(columns={"label": "pat_label"}))

    train_pids, test_pids = train_test_split(
        pat["SUBJECT_ID"], test_size=TEST_FRAC,
        stratify=pat["pat_label"], random_state=RANDOM_STATE)
    train_pids, test_pids = set(train_pids), set(test_pids)

    train_pool = df[df["SUBJECT_ID"].isin(train_pids)].copy()
    test_base  = df[df["SUBJECT_ID"].isin(test_pids)].copy()

    normal_pool   = train_pool[train_pool["label"] == 1]
    abnormal_pool = train_pool[train_pool["label"] == 0]
    minority_n    = min(len(normal_pool), len(abnormal_pool))

    if len(normal_pool) > len(abnormal_pool):
        sampled  = normal_pool.sample(n=minority_n, random_state=RANDOM_STATE)
        leftover = normal_pool.drop(index=sampled.index)
        train_df = pd.concat([sampled, abnormal_pool])
    else:
        sampled  = abnormal_pool.sample(n=minority_n, random_state=RANDOM_STATE)
        leftover = abnormal_pool.drop(index=sampled.index)
        train_df = pd.concat([normal_pool, sampled])

    train_df = train_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    test_df  = pd.concat([test_base, leftover]).reset_index(drop=True)

    print(f"  Train: {len(train_df)} rows  "
          f"(normal={( train_df['label']==1).sum()}, "
          f"abnormal={(train_df['label']==0).sum()})  ← balanced ✓")
    print(f"  Test : {len(test_df)} rows  "
          f"(normal={(test_df['label']==1).sum()}, "
          f"abnormal={(test_df['label']==0).sum()})")
    return train_df, test_df


def preprocess(train_df, test_df, feature_cols):
    """
    Pipeline: Median Impute → Winsorise (1–99 pct) → MinMaxScale to [-π, π]

    Why MinMaxScaler (not StandardScaler) for quantum?
    ---------------------------------------------------
    Quantum rotation gates RY(θ) are periodic with period 2π.
    Scaling features to [-π, π] ensures:
      • Full Bloch sphere coverage (no wasted angular range).
      • No aliasing from values outside [-π, π].
    StandardScaler can produce unbounded values after winsorisation.
    """
    imp  = SimpleImputer(strategy="median")
    wins = Winsorizer(lower_pct=1.0, upper_pct=99.0)
    sc   = MinMaxScaler(feature_range=(-np.pi, np.pi))

    X_tr = sc.fit_transform(wins.fit_transform(imp.fit_transform(train_df[feature_cols].values)))
    X_te = sc.transform(wins.transform(imp.transform(test_df[feature_cols].values)))
    y_tr = train_df["label"].values.astype(np.float32)
    y_te = test_df["label"].values.astype(np.float32)

    n_clip = int((wins.transform(imp.transform(train_df[feature_cols].values)) !=
                  imp.transform(train_df[feature_cols].values)).sum())
    print(f"  Winsorizer: {n_clip} train values clipped")
    return imp, wins, sc, X_tr, y_tr, X_te, y_te


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 ─ Quantum Circuit Definition
# ══════════════════════════════════════════════════════════════════════════════

# PennyLane device: lightning.qubit is C++-accelerated (much faster than
# default.qubit for simulation)
try:
    dev = qml.device("lightning.qubit", wires=N_QUBITS)
    print(f"  Using lightning.qubit (C++ accelerated)")
except Exception:
    dev = qml.device("default.qubit", wires=N_QUBITS)
    print(f"  Using default.qubit")


@qml.qnode(dev, interface="torch", diff_method="adjoint")
def quantum_circuit(inputs, weights):
    """
    Data Re-uploading Variational Quantum Circuit.

    Parameters
    ----------
    inputs  : tensor of shape (N_FEATURES,) — scaled to [-π, π]
    weights : tensor of shape (N_LAYERS, N_QUBITS, 2) — trainable params

    Architecture per block l (0 … N_LAYERS-1):
      1. Feature upload  : RY(inputs[l*n_q + q]) on each qubit q
      2. Variational RY  : RY(weights[l, q, 0]) on each qubit q
      3. Variational RZ  : RZ(weights[l, q, 1]) on each qubit q
      4. Entanglement    : CNOT ring  q → (q+1) % N_QUBITS

    Returns ⟨Z⟩ expectation value on qubit 0 ∈ [-1, +1].
    """
    for layer in range(N_LAYERS):
        # ── 1. Encode a chunk of N_QUBITS features ──────────────────────
        for q in range(N_QUBITS):
            feat_idx = layer * N_QUBITS + q
            if feat_idx < N_FEATURES:
                qml.RY(inputs[feat_idx], wires=q)

        # ── 2 & 3. Trainable rotations per qubit ────────────────────────
        for q in range(N_QUBITS):
            qml.RY(weights[layer, q, 0], wires=q)
            qml.RZ(weights[layer, q, 1], wires=q)

        # ── 4. Ring CNOT entanglement ────────────────────────────────────
        for q in range(N_QUBITS):
            qml.CNOT(wires=[q, (q + 1) % N_QUBITS])

    # Measure ⟨Z⟩ on qubit 0
    return qml.expval(qml.PauliZ(0))


class QVCModel(nn.Module):
    """
    PyTorch wrapper around the PennyLane quantum circuit.

    Holds the 50 trainable weights (N_LAYERS × N_QUBITS × 2) as a
    torch.nn.Parameter so PyTorch's Adam optimiser can update them.

    Forward pass:
      1. Run quantum circuit for each sample → expectation value in [-1, 1]
      2. Apply sigmoid → probability in [0, 1]  (P(normal))
    """
    def __init__(self, n_layers, n_qubits):
        super().__init__()
        weight_shape = (n_layers, n_qubits, 2)
        # Initialise weights with small random values (avoid barren plateaus)
        init_weights = torch.randn(weight_shape, dtype=torch.float32) * 0.01
        self.weights = nn.Parameter(init_weights)

    def forward(self, x):
        # Process batch sample by sample (quantum circuits are not batched natively)
        outputs = torch.stack([
            quantum_circuit(x[i], self.weights) for i in range(x.shape[0])
        ])
        return torch.sigmoid(outputs)   # P(normal=1)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 ─ Training loop
# ══════════════════════════════════════════════════════════════════════════════

def train_qvc(X_tr, y_tr, X_te, y_te):
    """
    Train the QVC model using Adam optimiser and binary cross-entropy loss.

    Key concepts:
    • Parameter-shift rule: PennyLane computes exact quantum gradients by
      evaluating the circuit at θ + π/2 and θ - π/2 for each parameter.
      This is the quantum analogue of backpropagation.
    • Adjoint differentiation: A faster alternative that reverses the circuit
      to compute gradients in one forward pass (used via diff_method='adjoint').
    • Barren plateaus: In deep quantum circuits, gradients can vanish
      exponentially. Mitigated here with shallow circuits (5 layers) and
      small weight initialisation.
    """
    torch.manual_seed(RANDOM_STATE)
    model = QVCModel(N_LAYERS, N_QUBITS)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.float32)

    dataset = TensorDataset(X_tr_t, y_tr_t)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(N_EPOCHS):
        model.train()
        ep_loss, ep_correct = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            ep_loss    += loss.item() * len(xb)
            ep_correct += ((pred > 0.5).float() == yb).sum().item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_te_t)
            val_loss = criterion(val_pred, y_te_t).item()
            val_acc  = ((val_pred > 0.5).float() == y_te_t).float().mean().item()

        tr_loss = ep_loss / len(X_tr)
        tr_acc  = ep_correct / len(X_tr)
        train_losses.append(tr_loss); val_losses.append(val_loss)
        train_accs.append(tr_acc);    val_accs.append(val_acc)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:>3}/{N_EPOCHS}  "
                  f"train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"train_acc={tr_acc:.4f}  val_acc={val_acc:.4f}")

    history = dict(train_losses=train_losses, val_losses=val_losses,
                   train_accs=train_accs, val_accs=val_accs)
    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 ─ Inference & metrics
# ══════════════════════════════════════════════════════════════════════════════

def predict(model, X):
    model.eval()
    with torch.no_grad():
        prob = model(torch.tensor(X, dtype=torch.float32)).numpy()
    pred = (prob > 0.5).astype(int)
    return pred, prob


def compute_metrics(y_true, y_pred, y_prob, label="Test"):
    cm             = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    acc   = accuracy_score(y_true, y_pred)
    prec  = precision_score(y_true, y_pred, zero_division=0)
    rec   = recall_score(y_true, y_pred, zero_division=0)
    spec  = TN / (TN + FP) if (TN + FP) else 0.0
    f1b   = f1_score(y_true, y_pred, average="binary")
    f1m   = f1_score(y_true, y_pred, average="macro")
    f1w   = f1_score(y_true, y_pred, average="weighted")
    auc   = roc_auc_score(y_true, y_prob)

    sep = "═" * 62
    print(f"\n{sep}")
    print(f"  QVC-7  ({N_QUBITS} qubits, {N_FEATURES} features)  –  {label} Results")
    print(f"  Positive = normal (1)  |  Run: {RUN_TS}")
    print(sep)
    print(f"  Confusion Matrix")
    print(f"  {'':26s}  Pred Normal   Pred Abnormal")
    print(f"  {'Actual Normal':26s}     {TP:>6}          {FN:>6}    TP | FN")
    print(f"  {'Actual Abnormal':26s}     {FP:>6}          {TN:>6}    FP | TN")
    print(f"\n{'─'*62}")
    print(f"  TP={TP}  TN={TN}  FP={FP}  FN={FN}")
    print(f"{'─'*62}")
    print(f"  Accuracy                   : {acc:.4f}")
    print(f"  Precision   (TP/TP+FP)     : {prec:.4f}")
    print(f"  Recall      (TP/TP+FN)     : {rec:.4f}")
    print(f"  Specificity (TN/TN+FP)     : {spec:.4f}")
    print(f"  F1 binary                  : {f1b:.4f}")
    print(f"  F1 macro                   : {f1m:.4f}")
    print(f"  F1 weighted                : {f1w:.4f}")
    print(f"  ROC-AUC                    : {auc:.4f}")
    print(f"{'─'*62}")
    print(classification_report(y_true, y_pred,
                                target_names=["abnormal(0)", "normal(1)"]))
    print(sep)
    return dict(TP=int(TP),TN=int(TN),FP=int(FP),FN=int(FN),
                Accuracy=acc,Precision=prec,Recall=rec,Specificity=spec,
                F1_binary=f1b,F1_macro=f1m,F1_weighted=f1w,ROC_AUC=auc), cm


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 ─ Plots
# ══════════════════════════════════════════════════════════════════════════════

def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Abnormal(0)","Normal(1)"]).plot(
        ax=ax, colorbar=False, cmap="Purples")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i+0.28, f"({cm[i,j]/total*100:.1f}%)",
                    ha="center", va="center", fontsize=11, color="dimgray")
    ax.set_title(f"QVC-7 – Confusion Matrix\n"
                 f"{N_QUBITS} qubits | {N_LAYERS} layers | {N_FEATURES} features\n"
                 f"Generated: {RUN_TS}", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_roc(y_te, y_prob, auc_val, path):
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2.5, color="#7B1FA2",
            label=f"QVC-7  (AUC={auc_val:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#7B1FA2")
    ax.plot([0,1],[0,1],"k--",lw=1,label="Random")
    ax.set_xlabel("False Positive Rate",fontsize=11)
    ax.set_ylabel("True Positive Rate",fontsize=11)
    ax.set_title(f"QVC-7 – ROC Curve\nGenerated: {RUN_TS}",fontsize=11)
    ax.legend(loc="lower right",fontsize=11); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_training(history, path):
    """Plot training vs validation loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, N_EPOCHS + 1)

    ax1.plot(epochs, history["train_losses"], label="Train loss", color="#7B1FA2")
    ax1.plot(epochs, history["val_losses"],   label="Val loss",   color="#E91E63", ls="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss")
    ax1.set_title("Loss Curve"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_accs"], label="Train acc", color="#7B1FA2")
    ax2.plot(epochs, history["val_accs"],   label="Val acc",   color="#E91E63", ls="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve"); ax2.legend(); ax2.grid(alpha=0.3)

    fig.suptitle(f"QVC-7 Training History\nGenerated: {RUN_TS}", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_gradient_importance(model, X_sample, feature_cols, path):
    """
    Gradient-based feature importance for the quantum model.

    For each feature f, compute the average absolute gradient of the
    output (P(normal)) with respect to that feature across test samples.
    Features with larger gradients have more influence on the prediction.

    This is the quantum analogue of saliency maps from classical deep learning.
    """
    model.eval()
    X_t = torch.tensor(X_sample[:100], dtype=torch.float32, requires_grad=True)
    out = model(X_t)
    out.sum().backward()
    grad_importance = X_t.grad.abs().mean(dim=0).detach().numpy()

    imp = pd.Series(grad_importance, index=feature_cols).sort_values()
    colours = plt.cm.Purples(np.linspace(0.3, 0.95, len(imp)))
    fig, ax = plt.subplots(figsize=(9, 8))
    bars = ax.barh(imp.index, imp.values, color=colours, edgecolor="white", height=0.7)
    for bar, v in zip(bars, imp.values):
        ax.text(v + imp.max()*0.01, bar.get_y()+bar.get_height()/2,
                f"{v:.5f}", va="center", fontsize=8.5)
    ax.set_xlabel("Mean |∂Output/∂Feature|  –  gradient-based importance", fontsize=11)
    ax.set_title(f"QVC-7 – Feature Importance (Gradient-based)\n"
                 f"{N_QUBITS} qubits | {N_LAYERS} layers | {N_FEATURES} features\n"
                 f"Generated: {RUN_TS}", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")

    print("\n  Top-5 features by gradient importance:")
    for feat, val in imp.sort_values(ascending=False).head(5).items():
        print(f"    {feat:<42s}  {val:.6f}")


def save_metrics(m, path, train_df, test_df):
    with open(path, "w") as f:
        f.write(f"QVC-7 – Quantum Variational Circuit (7 qubits, 25 features)\n")
        f.write(f"Generated : {RUN_TS}\n" + "="*55 + "\n\n")
        f.write(f"Circuit   : {N_QUBITS} qubits, {N_LAYERS} encoding-variational blocks\n")
        f.write(f"Params    : {N_QUBITS*N_LAYERS*2} trainable (RY+RZ per qubit per layer)\n")
        f.write(f"Epochs    : {N_EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LEARNING_RATE}\n\n")
        f.write(f"Train: {len(train_df)} rows (normal={(train_df['label']==1).sum()}, "
                f"abnormal={(train_df['label']==0).sum()})\n")
        f.write(f"Test : {len(test_df)} rows (normal={(test_df['label']==1).sum()}, "
                f"abnormal={(test_df['label']==0).sum()})\n\n")
        f.write("Confusion Matrix:\n")
        f.write(f"  TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}\n\n")
        f.write("Performance Metrics:\n")
        for k in ["Accuracy","Precision","Recall","Specificity",
                  "F1_binary","F1_macro","F1_weighted","ROC_AUC"]:
            f.write(f"  {k:<20s}: {m[k]:.4f}\n")
    print(f"  Saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 62)
    print(f"  MODEL   : Quantum Variational Circuit (QVC-7)")
    print(f"  QUBITS  : {N_QUBITS}  |  LAYERS: {N_LAYERS}  |  FEATURES: {N_FEATURES}")
    print(f"  PARAMS  : {N_QUBITS*N_LAYERS*2} trainable circuit parameters")
    print(f"  Run     : {RUN_TS}")
    print("=" * 62)

    print("\n[0/8] Clearing previous QVC-7 results …"); cleanup(RESULTS_DIR)
    print("[1/8] Loading data, patient split, balancing …")
    train_df, test_df = load_split_balance(FEAT_CSV, FEATURE_COLS)

    print("\n[2/8] Preprocessing (Impute → Winsorise → MinMaxScale to [-π,π]) …")
    imp, wins, sc, X_tr, y_tr, X_te, y_te = preprocess(train_df, test_df, FEATURE_COLS)
    print(f"  X_train: {X_tr.shape}  X_test: {X_te.shape}")
    print(f"  Feature range: [{X_tr.min():.2f}, {X_tr.max():.2f}]")

    print(f"\n[3/8] Building QVC circuit ({N_QUBITS} qubits, {N_LAYERS} blocks) …")
    print(f"  Total trainable parameters: {N_QUBITS * N_LAYERS * 2}")
    print(f"  Entanglement: ring CNOT  q→(q+1)%{N_QUBITS}")
    print(f"  Measurement : ⟨Z⟩ on qubit 0")

    print(f"\n[4/8] Training QVC-7 ({N_EPOCHS} epochs, batch={BATCH_SIZE}, lr={LEARNING_RATE}) …")
    model, history = train_qvc(X_tr, y_tr, X_te, y_te)

    print("\n[5/8] Evaluating …")
    y_pred_te, y_prob_te = predict(model, X_te)
    y_pred_tr, _         = predict(model, X_tr)
    m, cm = compute_metrics(y_te, y_pred_te, y_prob_te)
    f1_tr = f1_score(y_tr, y_pred_tr, average="macro")
    print(f"  Train F1 macro: {f1_tr:.4f}  ← overfit check")

    print("\n[6/8] Saving plots …")
    plot_cm(cm,  RESULTS_DIR / "qvc7_confusion_matrix.png")
    plot_roc(y_te, y_prob_te, m["ROC_AUC"], RESULTS_DIR / "qvc7_roc_curve.png")
    plot_training(history, RESULTS_DIR / "qvc7_training_curve.png")

    print("\n[7/8] Computing gradient-based feature importance …")
    plot_gradient_importance(model, X_te, FEATURE_COLS,
                             RESULTS_DIR / "qvc7_feature_importance.png")

    print("\n[8/8] Saving metrics & pipeline …")
    save_metrics(m, RESULTS_DIR / "qvc7_metrics.txt", train_df, test_df)
    with open(RESULTS_DIR / "model_qvc7_pipeline.pkl", "wb") as f:
        pickle.dump({"model_state": model.state_dict(),
                     "imputer": imp, "winsorizer": wins, "scaler": sc,
                     "features": FEATURE_COLS,
                     "n_qubits": N_QUBITS, "n_layers": N_LAYERS}, f)
    print("  Saved → model_qvc7_pipeline.pkl")

    print(f"\n{'='*62}")
    print(f"  All outputs in: {RESULTS_DIR}")
    for f in RESULT_FILES: print(f"    {f}")
    print("="*62)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
model_qvc4.py  ─  Quantum Variational Circuit (4 qubits, top-16 features)
==========================================================================

Why 4 qubits with top 16 features?
------------------------------------
  • 4 qubits × 4 encoding blocks = exactly 16 features with no padding.
  • Using only the top-16 SHAP-ranked features (from XGBoost) reduces noise
    and speeds up training — fewer parameters, shallower circuit.
  • Smaller Hilbert space (2⁴=16 dimensions vs 2⁵=32) → faster simulation.

Algorithm
---------
Same Variational Quantum Circuit (VQC) architecture as model_qvc5.py
but with:
  N_QUBITS = 4, N_LAYERS = 4, N_FEATURES = 16
  Total trainable parameters = 4 × 4 × 2 = 32

Top-16 features (ranked by XGBoost SHAP mean |value|):
   1. total_power                   9.  rise_time_s
   2. lf_hf_ratio                  10.  dominant_freq_amplitude
   3. aging_index                  11.  pulse_width_50pct_s
   4. spectral_entropy             12.  apg_d_wave
   5. pulse_interval_s             13.  apg_a_wave
   6. diastolic_phase_duration_s   14.  vpg_v_max
   7. systolic_phase_duration_s    15.  augmentation_index
   8. apg_c_wave                   16.  heart_rate_bpm

Circuit diagram for ONE block (4 qubits):
  q0: ──RY(x₀)──RY(α₀)──RZ(β₀)──●───────────────
  q1: ──RY(x₁)──RY(α₁)──RZ(β₁)──X──●────────────
  q2: ──RY(x₂)──RY(α₂)──RZ(β₂)─────X──●─────────
  q3: ──RY(x₃)──RY(α₃)──RZ(β₃)────────X──┐
      ←──────────────────────────────────── CNOT ring closes here

Output (all in results/)
  qvc4_metrics.txt
  qvc4_confusion_matrix.png
  qvc4_roc_curve.png
  qvc4_training_curve.png
  qvc4_feature_importance.png
  model_qvc4_pipeline.pkl
"""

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
N_QUBITS      = 4
N_FEATURES    = 16
N_LAYERS      = N_FEATURES // N_QUBITS   # 4 blocks
BATCH_SIZE    = 32
N_EPOCHS      = 60
LEARNING_RATE = 0.01

RUN_TS = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

# Top 16 features by XGBoost SHAP mean |value|
FEATURE_COLS = [
    "total_power", "lf_hf_ratio", "aging_index", "spectral_entropy",
    "pulse_interval_s", "diastolic_phase_duration_s", "systolic_phase_duration_s",
    "apg_c_wave", "rise_time_s", "dominant_freq_amplitude",
    "pulse_width_50pct_s", "apg_d_wave", "apg_a_wave",
    "vpg_v_max", "augmentation_index", "heart_rate_bpm",
]

RESULT_FILES = [
    "qvc4_metrics.txt", "qvc4_confusion_matrix.png", "qvc4_roc_curve.png",
    "qvc4_training_curve.png", "qvc4_feature_importance.png",
    "model_qvc4_pipeline.pkl",
]

# ─────────────────────────────────────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────────────────────────────────────
def cleanup(results_dir):
    print("  Removing old QVC-4 result files …")
    for f in RESULT_FILES:
        p = results_dir / f
        if p.exists():
            p.unlink(); print(f"    deleted {f}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 ─ Data (same patient-level balanced split)
# ══════════════════════════════════════════════════════════════════════════════

class Winsorizer(BaseEstimator, TransformerMixin):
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
          f"(normal={(train_df['label']==1).sum()}, "
          f"abnormal={(train_df['label']==0).sum()})  ← balanced ✓")
    print(f"  Test : {len(test_df)} rows  "
          f"(normal={(test_df['label']==1).sum()}, "
          f"abnormal={(test_df['label']==0).sum()})")
    return train_df, test_df


def preprocess(train_df, test_df, feature_cols):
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
# STEP 2 ─ Quantum Circuit (4 qubits)
# ══════════════════════════════════════════════════════════════════════════════

try:
    dev = qml.device("lightning.qubit", wires=N_QUBITS)
    print(f"  Using lightning.qubit")
except Exception:
    dev = qml.device("default.qubit", wires=N_QUBITS)
    print(f"  Using default.qubit")


@qml.qnode(dev, interface="torch", diff_method="adjoint")
def quantum_circuit(inputs, weights):
    """
    4-qubit VQC with 4 data re-uploading blocks (one per 4 features).

    Each block:
      RY(feature) encoding  → trainable RY(α)+RZ(β)  → ring CNOT
    Measurement: ⟨Z⟩ on qubit 0.
    """
    for layer in range(N_LAYERS):
        for q in range(N_QUBITS):
            feat_idx = layer * N_QUBITS + q
            if feat_idx < N_FEATURES:
                qml.RY(inputs[feat_idx], wires=q)
        for q in range(N_QUBITS):
            qml.RY(weights[layer, q, 0], wires=q)
            qml.RZ(weights[layer, q, 1], wires=q)
        for q in range(N_QUBITS):
            qml.CNOT(wires=[q, (q + 1) % N_QUBITS])
    return qml.expval(qml.PauliZ(0))


class QVCModel(nn.Module):
    def __init__(self, n_layers, n_qubits):
        super().__init__()
        init_weights = torch.randn(n_layers, n_qubits, 2, dtype=torch.float32) * 0.01
        self.weights = nn.Parameter(init_weights)

    def forward(self, x):
        outputs = torch.stack([
            quantum_circuit(x[i], self.weights) for i in range(x.shape[0])
        ])
        return torch.sigmoid(outputs)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 ─ Training
# ══════════════════════════════════════════════════════════════════════════════

def train_qvc(X_tr, y_tr, X_te, y_te):
    torch.manual_seed(RANDOM_STATE)
    model     = QVCModel(N_LAYERS, N_QUBITS)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t),
                        batch_size=BATCH_SIZE, shuffle=True)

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

        model.eval()
        with torch.no_grad():
            vp   = model(X_te_t)
            vloss = criterion(vp, y_te_t).item()
            vacc  = ((vp > 0.5).float() == y_te_t).float().mean().item()

        tr_loss = ep_loss / len(X_tr)
        tr_acc  = ep_correct / len(X_tr)
        train_losses.append(tr_loss); val_losses.append(vloss)
        train_accs.append(tr_acc);    val_accs.append(vacc)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:>3}/{N_EPOCHS}  "
                  f"train_loss={tr_loss:.4f}  val_loss={vloss:.4f}  "
                  f"train_acc={tr_acc:.4f}  val_acc={vacc:.4f}")

    return model, dict(train_losses=train_losses, val_losses=val_losses,
                       train_accs=train_accs, val_accs=val_accs)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 ─ Inference, metrics, plots (identical structure to qvc5)
# ══════════════════════════════════════════════════════════════════════════════

def predict(model, X):
    model.eval()
    with torch.no_grad():
        prob = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return (prob > 0.5).astype(int), prob


def compute_metrics(y_true, y_pred, y_prob):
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
    print(f"  QVC-4  ({N_QUBITS} qubits, {N_FEATURES} features)  –  Test Results")
    print(f"  Positive = normal (1)  |  Run: {RUN_TS}")
    print(sep)
    print(f"  {'':26s}  Pred Normal   Pred Abnormal")
    print(f"  {'Actual Normal':26s}     {TP:>6}          {FN:>6}    TP | FN")
    print(f"  {'Actual Abnormal':26s}     {FP:>6}          {TN:>6}    FP | TN")
    print(f"\n{'─'*62}")
    print(f"  TP={TP}  TN={TN}  FP={FP}  FN={FN}")
    print(f"  Accuracy    : {acc:.4f}  |  Precision  : {prec:.4f}")
    print(f"  Recall      : {rec:.4f}  |  Specificity: {spec:.4f}")
    print(f"  F1 binary   : {f1b:.4f}  |  F1 macro   : {f1m:.4f}")
    print(f"  F1 weighted : {f1w:.4f}  |  ROC-AUC    : {auc:.4f}")
    print(f"{'─'*62}")
    print(classification_report(y_true, y_pred, target_names=["abnormal(0)","normal(1)"]))
    print(sep)
    return dict(TP=int(TP),TN=int(TN),FP=int(FP),FN=int(FN),
                Accuracy=acc,Precision=prec,Recall=rec,Specificity=spec,
                F1_binary=f1b,F1_macro=f1m,F1_weighted=f1w,ROC_AUC=auc), cm


def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Abnormal(0)","Normal(1)"]).plot(
        ax=ax, colorbar=False, cmap="Greens")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i+0.28, f"({cm[i,j]/total*100:.1f}%)",
                    ha="center", va="center", fontsize=11, color="dimgray")
    ax.set_title(f"QVC-4 – Confusion Matrix\n"
                 f"{N_QUBITS} qubits | {N_LAYERS} layers | top-{N_FEATURES} features\n"
                 f"Generated: {RUN_TS}", fontsize=10)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_roc(y_te, y_prob, auc_val, path):
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2.5, color="#2E7D32",
            label=f"QVC-4  (AUC={auc_val:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#2E7D32")
    ax.plot([0,1],[0,1],"k--",lw=1,label="Random")
    ax.set_xlabel("False Positive Rate",fontsize=11)
    ax.set_ylabel("True Positive Rate",fontsize=11)
    ax.set_title(f"QVC-4 – ROC Curve\nGenerated: {RUN_TS}",fontsize=11)
    ax.legend(loc="lower right",fontsize=11); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_training(history, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, N_EPOCHS + 1)
    ax1.plot(epochs, history["train_losses"], label="Train loss", color="#2E7D32")
    ax1.plot(epochs, history["val_losses"],   label="Val loss",   color="#F57F17", ls="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss")
    ax1.set_title("Loss Curve"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(epochs, history["train_accs"], label="Train acc", color="#2E7D32")
    ax2.plot(epochs, history["val_accs"],   label="Val acc",   color="#F57F17", ls="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.suptitle(f"QVC-4 Training History  (top-{N_FEATURES} features)\n"
                 f"Generated: {RUN_TS}", fontsize=11)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_gradient_importance(model, X_sample, feature_cols, path):
    model.eval()
    X_t = torch.tensor(X_sample[:100], dtype=torch.float32, requires_grad=True)
    out = model(X_t)
    out.sum().backward()
    grad_imp = X_t.grad.abs().mean(dim=0).detach().numpy()

    imp = pd.Series(grad_imp, index=feature_cols).sort_values()
    colours = plt.cm.Greens(np.linspace(0.3, 0.95, len(imp)))
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(imp.index, imp.values, color=colours, edgecolor="white", height=0.7)
    for bar, v in zip(bars, imp.values):
        ax.text(v + imp.max()*0.01, bar.get_y()+bar.get_height()/2,
                f"{v:.5f}", va="center", fontsize=9)
    ax.set_xlabel("Mean |∂Output/∂Feature|  –  gradient importance", fontsize=11)
    ax.set_title(f"QVC-4 – Feature Importance (Gradient-based)\n"
                 f"Top-{N_FEATURES} SHAP features | {N_QUBITS} qubits\n"
                 f"Generated: {RUN_TS}", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")
    print("\n  Top-5 features by gradient importance:")
    for feat, val in imp.sort_values(ascending=False).head(5).items():
        print(f"    {feat:<42s}  {val:.6f}")


def save_metrics(m, path, train_df, test_df):
    with open(path, "w") as f:
        f.write(f"QVC-4 – Quantum Variational Circuit (4 qubits, top-16 features)\n")
        f.write(f"Generated : {RUN_TS}\n" + "="*55 + "\n\n")
        f.write(f"Circuit   : {N_QUBITS} qubits, {N_LAYERS} encoding-variational blocks\n")
        f.write(f"Params    : {N_QUBITS*N_LAYERS*2} trainable\n")
        f.write(f"Features  : top-{N_FEATURES} by XGBoost SHAP\n")
        f.write(f"Epochs    : {N_EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LEARNING_RATE}\n\n")
        f.write(f"Train: {len(train_df)} rows (normal={(train_df['label']==1).sum()}, "
                f"abnormal={(train_df['label']==0).sum()})\n")
        f.write(f"Test : {len(test_df)} rows (normal={(test_df['label']==1).sum()}, "
                f"abnormal={(test_df['label']==0).sum()})\n\n")
        f.write("Top-16 features used:\n")
        for i, f2 in enumerate(FEATURE_COLS):
            f.write(f"  {i+1:>2}. {f2}\n")
        f.write("\nConfusion Matrix:\n")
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
    print(f"  MODEL   : Quantum Variational Circuit (QVC-4)")
    print(f"  QUBITS  : {N_QUBITS}  |  LAYERS: {N_LAYERS}  |  FEATURES: {N_FEATURES}")
    print(f"  PARAMS  : {N_QUBITS*N_LAYERS*2} trainable circuit parameters")
    print(f"  INPUT   : top-{N_FEATURES} features by XGBoost SHAP importance")
    print(f"  Run     : {RUN_TS}")
    print("=" * 62)

    print("\n[0/8] Clearing previous QVC-4 results …"); cleanup(RESULTS_DIR)
    print("[1/8] Loading data, patient split, balancing …")
    train_df, test_df = load_split_balance(FEAT_CSV, FEATURE_COLS)

    print("\n[2/8] Preprocessing (Impute → Winsorise → MinMaxScale to [-π,π]) …")
    imp, wins, sc, X_tr, y_tr, X_te, y_te = preprocess(train_df, test_df, FEATURE_COLS)
    print(f"  X_train: {X_tr.shape}  X_test: {X_te.shape}")

    print(f"\n[3/8] Building QVC circuit ({N_QUBITS} qubits, {N_LAYERS} blocks) …")
    print(f"  Total trainable parameters: {N_QUBITS * N_LAYERS * 2}")

    print(f"\n[4/8] Training QVC-4 ({N_EPOCHS} epochs, batch={BATCH_SIZE}, lr={LEARNING_RATE}) …")
    model, history = train_qvc(X_tr, y_tr, X_te, y_te)

    print("\n[5/8] Evaluating …")
    y_pred_te, y_prob_te = predict(model, X_te)
    y_pred_tr, _         = predict(model, X_tr)
    m, cm = compute_metrics(y_te, y_pred_te, y_prob_te)
    print(f"  Train F1 macro: {f1_score(y_tr, y_pred_tr, average='macro'):.4f}  ← overfit check")

    print("\n[6/8] Saving plots …")
    plot_cm(cm,  RESULTS_DIR / "qvc4_confusion_matrix.png")
    plot_roc(y_te, y_prob_te, m["ROC_AUC"], RESULTS_DIR / "qvc4_roc_curve.png")
    plot_training(history, RESULTS_DIR / "qvc4_training_curve.png")

    print("\n[7/8] Gradient-based feature importance …")
    plot_gradient_importance(model, X_te, FEATURE_COLS,
                             RESULTS_DIR / "qvc4_feature_importance.png")

    print("\n[8/8] Saving metrics & pipeline …")
    save_metrics(m, RESULTS_DIR / "qvc4_metrics.txt", train_df, test_df)
    with open(RESULTS_DIR / "model_qvc4_pipeline.pkl", "wb") as f:
        pickle.dump({"model_state": model.state_dict(),
                     "imputer": imp, "winsorizer": wins, "scaler": sc,
                     "features": FEATURE_COLS,
                     "n_qubits": N_QUBITS, "n_layers": N_LAYERS}, f)
    print("  Saved → model_qvc4_pipeline.pkl")

    print(f"\n{'='*62}")
    print(f"  All outputs in: {RESULTS_DIR}")
    for f in RESULT_FILES: print(f"    {f}")
    print("="*62)


if __name__ == "__main__":
    main()

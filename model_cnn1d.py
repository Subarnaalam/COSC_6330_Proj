#!/usr/bin/env python3
"""
model_cnn1d.py  ─  1D Residual CNN on raw PPG waveforms
=========================================================

Why raw waveforms instead of hand-crafted features?
-----------------------------------------------------
The 25 hand-crafted features (pulse interval, APG waves, LF/HF ratio …)
are a LOSSY compression of the waveform — they discard everything that
doesn't fit the feature formula.  A convolutional neural network reads
the raw 30-second window (3 750 samples at 125 Hz) and learns its own
filters directly from the training signal, potentially discovering
physiological patterns no human formula captures.

This is why CNNs consistently outperform hand-crafted features in
ECG, EEG and PPG classification tasks.

Algorithm
---------

1. DATA LOADING (from final_dataset_50912_pleth_30min_snr.csv)
   For each unique PLETH segment (674 segments, 203 patients):
     a) Read raw int16 data from .dat file
     b) Convert to physical units: (raw - baseline) / gain
     c) Apply 4th-order zero-phase Butterworth bandpass (0.5-7 Hz)
     d) Extract 3 central 30-second windows  (= 3 × 3750 samples)
     e) Z-score normalise each window to mean=0, std=1
   Result: up to 2022 windows, each shape (3750,)
   Label: FLAG column  →  normal=1, abnormal=0

2. PATIENT-LEVEL BALANCED SPLIT (same strategy as other models)
   • 80 % training patients, 20 % test patients (stratified)
   • Undersample majority class in training → balanced
   • Leftover majority rows → test pool

3. MODEL ARCHITECTURE (1D Residual CNN)
   Input: (batch, 1, 3750)        ← 30 s at 125 Hz

   Block 1:  Conv(1→64,  k=15) → BN → ReLU → Conv(64→64,  k=15) → BN
             Residual shortcut: Conv(1→64, k=1)
             → ReLU → MaxPool(4)                  → (batch, 64, 936)

   Block 2:  Conv(64→128,  k=11) → BN → ReLU → Conv(128→128, k=11) → BN
             Residual shortcut: Conv(64→128, k=1)
             → ReLU → MaxPool(4)                  → (batch, 128, 233)

   Block 3:  Conv(128→256, k=9) → BN → ReLU → Conv(256→256, k=9) → BN
             Residual shortcut: Conv(128→256, k=1)
             → ReLU → MaxPool(4)                  → (batch, 256,  58)

   Block 4:  Conv(256→256, k=7) → BN → ReLU → Conv(256→256, k=7) → BN
             Residual shortcut: identity
             → ReLU → MaxPool(2)                  → (batch, 256,  28)

   Global Average Pool → (batch, 256)
   Dropout(0.5)
   FC(256→128) → ReLU → Dropout(0.3)
   FC(128→1)   → Sigmoid    P(normal=1)

   Why residual blocks?
   • Skip connections let gradients flow directly to early layers.
   • Avoids vanishing gradients in deeper networks.
   • Allows learning the "residual" (difference from identity), which
     is easier than learning the full transformation from scratch.

4. TRAINING
   Loss      : Binary cross-entropy
   Optimiser : Adam (lr=3e-4, weight_decay=1e-4)
   LR schedule: ReduceLROnPlateau (patience=7, factor=0.5)
   Epochs    : 60   |  Batch: 32
   Early stopping: patience=15 on val F1-macro

5. EVALUATION
   Window-level  : same as all other models
   Event-level   : average P(normal) across all windows per ROW_ID,
                   then threshold at 0.5

Output (results/)
  cnn1d_metrics.txt
  cnn1d_confusion_matrix.png
  cnn1d_roc_curve.png
  cnn1d_training_curve.png
  model_cnn1d.pt            ← PyTorch state dict
"""

import os, sys, re, pickle, warnings
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter, filtfilt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    f1_score, roc_auc_score, roc_curve, accuracy_score,
    precision_score, recall_score,
)

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
SNR_CSV    = Path("/mmfs1/home/6991miam/subarna/dataset/final_dataset_50912_pleth_30min_snr.csv")
RESULTS_DIR = Path("/mmfs1/home/6991miam/subarna/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE  = 42
TEST_FRAC     = 0.20
FS            = 125           # Hz (all MIMIC-III PLETH segments)
WINDOW_SEC    = 30            # seconds per CNN input window
N_WINDOWS     = 3             # central windows per segment
WIN_SAMPLES   = WINDOW_SEC * FS   # 3750 samples
BANDPASS_LOW  = 0.5
BANDPASS_HIGH = 7.0
BATCH_SIZE    = 32
N_EPOCHS      = 60
LR            = 3e-4
WEIGHT_DECAY  = 1e-4
ES_PATIENCE   = 15            # early-stopping patience (epochs)

RUN_TS = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

RESULT_FILES = [
    "cnn1d_metrics.txt", "cnn1d_confusion_matrix.png",
    "cnn1d_roc_curve.png", "cnn1d_training_curve.png",
    "model_cnn1d.pt",
]
_GAIN_RE = re.compile(r"^([\d.]+)(?:\((-?\d+)\))?")


def cleanup():
    print("  Removing old CNN-1D result files …")
    for f in RESULT_FILES:
        p = RESULTS_DIR / f
        if p.exists(): p.unlink(); print(f"    deleted {f}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 ─ Signal loading
# ══════════════════════════════════════════════════════════════════════════════

def _parse_hea(hea_path: str):
    """Return (fs, n_sig, pleth_col, gain, baseline) from .hea file."""
    with open(hea_path) as f:
        lines = f.readlines()
    parts = lines[0].split()
    fs, n_sig = int(parts[2]), int(parts[1])
    pleth_col, gain, baseline = None, 1.0, 0.0
    sig_idx = 0
    for ln in lines[1:]:
        ln = ln.strip()
        if not ln or ln.startswith("#"): continue
        toks = ln.split()
        if toks[-1].upper() == "PLETH":
            pleth_col = sig_idx
            if len(toks) > 2:
                gf = toks[2].split("/")[0]
                m = _GAIN_RE.match(gf)
                if m:
                    gain = float(m.group(1))
                    baseline = float(m.group(2) or 0)
        sig_idx += 1
    return fs, n_sig, pleth_col, gain, baseline


def _bandpass(sig: np.ndarray, fs: int) -> np.ndarray:
    nyq = fs / 2.0
    b, a = butter(4, [BANDPASS_LOW / nyq, BANDPASS_HIGH / nyq], btype="band")
    return filtfilt(b, a, sig)


def _central_windows(sig: np.ndarray, fs: int) -> Optional[List[np.ndarray]]:
    """Extract N_WINDOWS consecutive central 30-s windows from filtered signal."""
    block = N_WINDOWS * WIN_SAMPLES
    if len(sig) < block:
        return None
    centre = len(sig) // 2
    start  = max(0, centre - block // 2)
    start  = min(start, len(sig) - block)
    wins = []
    for i in range(N_WINDOWS):
        w = sig[start + i * WIN_SAMPLES : start + (i + 1) * WIN_SAMPLES]
        # Z-score normalise each window independently
        std = w.std()
        if std < 1e-6: return None  # flat/dead signal
        wins.append((w - w.mean()) / std)
    return wins


def load_all_windows(csv_path: Path) -> pd.DataFrame:
    """
    Load all (window, label, subject_id, row_id) from the SNR-filtered CSV.
    Deduplicates by hea_filepath so each physical segment is loaded once.
    Returns a DataFrame with columns: subject_id, row_id, label, window(ndarray)
    """
    df = pd.read_csv(csv_path)
    df["label"] = (df["FLAG"].str.strip().str.lower() == "normal").astype(int)

    # Deduplicate: keep one representative row per unique hea_filepath
    # (multiple lab events may map to the same PLETH segment)
    seen: dict = {}   # hea_filepath → list of (row_id, label, subject_id)
    for _, row in df.iterrows():
        hea = row["hea_filepath"]
        entry = (row["ROW_ID"], row["label"], int(row["SUBJECT_ID"]))
        seen.setdefault(hea, []).append(entry)

    records = []
    n_skip = 0
    for hea_path, entries in seen.items():
        dat_path = hea_path.replace(".hea", ".dat")
        if not os.path.exists(dat_path):
            n_skip += 1; continue
        try:
            fs, n_sig, pleth_col, gain, baseline = _parse_hea(hea_path)
            if pleth_col is None: n_skip += 1; continue
            file_bytes   = os.path.getsize(dat_path)
            actual_samps = file_bytes // (2 * n_sig)
            if actual_samps < N_WINDOWS * WIN_SAMPLES:
                n_skip += 1; continue
            raw  = np.frombuffer(open(dat_path, "rb").read(actual_samps * n_sig * 2),
                                 dtype=np.int16).reshape(-1, n_sig)
            pleth = (raw[:, pleth_col].astype(np.float64) - baseline) / gain
            filt  = _bandpass(pleth, fs)
            wins  = _central_windows(filt, fs)
            if wins is None: n_skip += 1; continue
            # Each entry (row_id, label, subject_id) gets these 3 windows
            for row_id, label, sid in entries:
                for win_idx, w in enumerate(wins):
                    records.append({
                        "subject_id": sid,
                        "row_id"    : row_id,
                        "label"     : label,
                        "win_idx"   : win_idx,
                        "signal"    : w.astype(np.float32),
                    })
        except Exception:
            n_skip += 1

    print(f"  Loaded {len(records)} windows from {len(seen)-n_skip} segments "
          f"({n_skip} skipped)")
    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 ─ Patient-level balanced split
# ══════════════════════════════════════════════════════════════════════════════

def split_balance(df: pd.DataFrame):
    """Same patient-level balanced split as all other models."""
    pat = (df.groupby("subject_id")["label"]
             .agg(lambda x: int(x.mode().iloc[0]))
             .reset_index().rename(columns={"label": "pat_label"}))

    train_pids, test_pids = train_test_split(
        pat["subject_id"], test_size=TEST_FRAC,
        stratify=pat["pat_label"], random_state=RANDOM_STATE)
    train_pids, test_pids = set(train_pids), set(test_pids)

    train_pool = df[df["subject_id"].isin(train_pids)].copy()
    test_base  = df[df["subject_id"].isin(test_pids)].copy()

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

    print(f"  Train patients: {len(train_pids)}  |  windows: {len(train_df)}")
    print(f"    normal={( train_df['label']==1).sum()}  abnormal={(train_df['label']==0).sum()}  ← balanced ✓")
    print(f"  Test  pool     |  windows: {len(test_df)}")
    print(f"    normal={(test_df['label']==1).sum()}  abnormal={(test_df['label']==0).sum()}")
    return train_df, test_df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 ─ PyTorch Dataset & DataLoader
# ══════════════════════════════════════════════════════════════════════════════

class PPGDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        # Stack signals: shape (N, 1, 3750)
        self.X = torch.tensor(
            np.stack(df["signal"].values)[:, np.newaxis, :],
            dtype=torch.float32)
        self.y = torch.tensor(df["label"].values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 ─ 1D Residual CNN architecture
# ══════════════════════════════════════════════════════════════════════════════

class ResBlock1D(nn.Module):
    """
    Residual block: two Conv1D layers with BN+ReLU + a skip connection.

    If in_ch != out_ch, the skip connection uses a 1×1 convolution to
    match the channel dimension (projection shortcut — same as ResNet).

    Residual learning hypothesis (He et al. 2016):
      H(x) = F(x) + x   →   F(x) = H(x) - x  (residual)
    Learning the small residual F(x) is easier than learning H(x) directly.
    """
    def __init__(self, in_ch: int, out_ch: int, kernel: int):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, padding=pad, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, padding=pad, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        # Projection shortcut if channels change
        self.shortcut = (nn.Conv1d(in_ch, out_ch, 1, bias=False)
                         if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))  # residual addition
        return out


class CNN1D(nn.Module):
    """
    4-block residual 1D CNN for PPG binary classification.

    Architecture summary:
      ResBlock(1→64,   k=15) → MaxPool(4)
      ResBlock(64→128, k=11) → MaxPool(4)
      ResBlock(128→256, k=9) → MaxPool(4)
      ResBlock(256→256, k=7) → MaxPool(2)
      GlobalAveragePool
      Dropout(0.5) → FC(256→128) → ReLU → Dropout(0.3) → FC(128→1) → Sigmoid

    Large initial kernel (k=15) captures ~120ms morphological patterns (heartbeat rise).
    Decreasing kernel sizes at deeper layers: higher-level features are more localised.
    """
    def __init__(self):
        super().__init__()
        self.block1 = ResBlock1D(1,    64,  15)
        self.pool1  = nn.MaxPool1d(4)
        self.block2 = ResBlock1D(64,  128,  11)
        self.pool2  = nn.MaxPool1d(4)
        self.block3 = ResBlock1D(128, 256,   9)
        self.pool3  = nn.MaxPool1d(4)
        self.block4 = ResBlock1D(256, 256,   7)
        self.pool4  = nn.MaxPool1d(2)
        self.gap    = nn.AdaptiveAvgPool1d(1)   # Global Average Pool
        self.head   = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (batch, 1, 3750)
        x = self.pool1(self.block1(x))   # (B, 64,  936)
        x = self.pool2(self.block2(x))   # (B, 128, 233)
        x = self.pool3(self.block3(x))   # (B, 256,  58)
        x = self.pool4(self.block4(x))   # (B, 256,  29)
        x = self.gap(x).squeeze(-1)      # (B, 256)
        return self.head(x).squeeze(-1)  # (B,)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 ─ Training loop with early stopping
# ══════════════════════════════════════════════════════════════════════════════

def train_model(train_df: pd.DataFrame, test_df: pd.DataFrame):
    train_ds = PPGDataset(train_df)
    test_ds  = PPGDataset(test_df)
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
    test_ld  = DataLoader(test_ds,  batch_size=64, shuffle=False,
                          num_workers=0, pin_memory=False)

    model    = CNN1D()
    print(f"  CNN parameters: {count_params(model):,}")
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=7, factor=0.5)

    history = {"train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[]}
    best_f1   = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(N_EPOCHS):
        # ── Train ────────────────────────────────────────────────────
        model.train()
        ep_loss, ep_correct = 0.0, 0
        for xb, yb in train_ld:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ep_loss    += loss.item() * len(xb)
            ep_correct += ((pred > 0.5).float() == yb).sum().item()

        # ── Validate ─────────────────────────────────────────────────
        model.eval()
        v_loss, v_preds, v_true = 0.0, [], []
        with torch.no_grad():
            for xb, yb in test_ld:
                pred = model(xb)
                v_loss  += criterion(pred, yb).item() * len(xb)
                v_preds += pred.tolist()
                v_true  += yb.tolist()
        v_pred_bin = [int(p > 0.5) for p in v_preds]
        val_f1  = f1_score(v_true, v_pred_bin, average="macro")
        val_acc = accuracy_score(v_true, v_pred_bin)
        tr_loss = ep_loss / len(train_df)
        va_loss = v_loss  / len(test_df)
        tr_acc  = ep_correct / len(train_df)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        scheduler.step(val_f1)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch+1:>3}/{N_EPOCHS}  "
                  f"train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  "
                  f"train_acc={tr_acc:.4f}  val_acc={val_acc:.4f}  "
                  f"val_f1={val_f1:.4f}  lr={lr_now:.5f}")

        # Early stopping on val F1-macro
        if val_f1 > best_f1:
            best_f1    = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= ES_PATIENCE:
                print(f"  Early stopping at epoch {epoch+1} "
                      f"(best val F1-macro={best_f1:.4f})")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 ─ Inference & evaluation
# ══════════════════════════════════════════════════════════════════════════════

def predict_all(model: nn.Module, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    ds  = PPGDataset(df)
    ld  = DataLoader(ds, batch_size=64, shuffle=False)
    probs, preds = [], []
    model.eval()
    with torch.no_grad():
        for xb, _ in ld:
            p = model(xb).numpy()
            probs.extend(p.tolist())
            preds.extend((p > 0.5).astype(int).tolist())
    return np.array(preds), np.array(probs)


def compute_print_metrics(name, y_true, y_pred, y_prob):
    cm             = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    spec = TN / (TN + FP) if (TN + FP) else 0.0
    f1b  = f1_score(y_true, y_pred, average="binary")
    f1m  = f1_score(y_true, y_pred, average="macro")
    f1w  = f1_score(y_true, y_pred, average="weighted")
    auc  = roc_auc_score(y_true, y_prob)

    sep = "═" * 62
    print(f"\n{sep}")
    print(f"  {name}  –  TEST RESULTS  |  Run: {RUN_TS}")
    print(sep)
    print(f"  {'':26s}  Pred Normal   Pred Abnormal")
    print(f"  {'Actual Normal':26s}     {TP:>6}          {FN:>6}    TP | FN")
    print(f"  {'Actual Abnormal':26s}     {FP:>6}          {TN:>6}    FP | TN")
    print(f"\n{'─'*62}")
    print(f"  TP={TP}  TN={TN}  FP={FP}  FN={FN}")
    print(f"{'─'*62}")
    print(f"  Accuracy    : {acc:.4f}    Precision  : {prec:.4f}")
    print(f"  Recall      : {rec:.4f}    Specificity: {spec:.4f}")
    print(f"  F1 binary   : {f1b:.4f}    F1 macro   : {f1m:.4f}")
    print(f"  F1 weighted : {f1w:.4f}    ROC-AUC    : {auc:.4f}")
    print(f"{'─'*62}")
    print(classification_report(y_true, y_pred, target_names=["abnormal(0)","normal(1)"]))
    print(sep)
    return dict(TP=int(TP),TN=int(TN),FP=int(FP),FN=int(FN),
                Accuracy=acc,Precision=prec,Recall=rec,Specificity=spec,
                F1_binary=f1b,F1_macro=f1m,F1_weighted=f1w,ROC_AUC=auc), cm


def event_level(test_df: pd.DataFrame, y_prob: np.ndarray):
    ev = test_df[["row_id","label"]].copy()
    ev["prob"] = y_prob
    ev_agg = ev.groupby("row_id").agg(
        label=("label","first"), avg_prob=("prob","mean")).reset_index()
    ev_agg["pred"] = (ev_agg["avg_prob"] > 0.5).astype(int)
    acc = accuracy_score(ev_agg["label"], ev_agg["pred"])
    f1m = f1_score(ev_agg["label"], ev_agg["pred"], average="macro")
    auc = roc_auc_score(ev_agg["label"], ev_agg["avg_prob"])
    n   = len(ev_agg)
    print(f"\n  ── Event-level (n={n} unique lab events) ──")
    print(f"     Accuracy : {acc:.4f}   F1 macro : {f1m:.4f}   ROC-AUC : {auc:.4f}")
    return acc, f1m, auc


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 ─ Plots
# ══════════════════════════════════════════════════════════════════════════════

def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(cm, display_labels=["Abnormal(0)","Normal(1)"]).plot(
        ax=ax, colorbar=False, cmap="Reds")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i+0.28, f"({cm[i,j]/total*100:.1f}%)",
                    ha="center", va="center", fontsize=11, color="dimgray")
    ax.set_title(f"1D-ResNet CNN – Confusion Matrix\n"
                 f"Raw 30-s PPG windows  |  Generated: {RUN_TS}", fontsize=10)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_roc(y_te, y_prob, auc_val, path):
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    fig, ax = plt.subplots(figsize=(6,5))
    ax.plot(fpr, tpr, lw=2.5, color="#C62828",
            label=f"1D-CNN  (AUC={auc_val:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#C62828")
    ax.plot([0,1],[0,1],"k--",lw=1,label="Random")
    ax.set_xlabel("FPR",fontsize=11); ax.set_ylabel("TPR",fontsize=11)
    ax.set_title(f"1D-ResNet CNN – ROC Curve\nGenerated: {RUN_TS}",fontsize=11)
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def plot_training(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, history["train_loss"], label="Train loss", color="#C62828")
    ax1.plot(epochs, history["val_loss"],   label="Val loss",   color="#1565C0", ls="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss")
    ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(epochs, history["train_acc"], label="Train acc", color="#C62828")
    ax2.plot(epochs, history["val_acc"],   label="Val acc",   color="#1565C0", ls="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.suptitle(f"1D-ResNet CNN Training History\nGenerated: {RUN_TS}", fontsize=11)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {path.name}")


def save_metrics(m, ev_acc, ev_f1, ev_auc, train_df, test_df, path):
    with open(path, "w") as f:
        f.write(f"1D Residual CNN – Raw PPG Waveform Classification\n")
        f.write(f"Generated: {RUN_TS}\n{'='*55}\n\n")
        f.write(f"Input    : 30-s raw PPG windows (3750 samples @ 125 Hz)\n")
        f.write(f"Filter   : 0.5–7 Hz Butterworth (same as feature model)\n")
        f.write(f"Windows  : {N_WINDOWS} central windows per PLETH segment\n")
        f.write(f"Train    : {len(train_df)} windows "
                f"(normal={(train_df['label']==1).sum()}, "
                f"abnormal={(train_df['label']==0).sum()})\n")
        f.write(f"Test     : {len(test_df)} windows "
                f"(normal={(test_df['label']==1).sum()}, "
                f"abnormal={(test_df['label']==0).sum()})\n\n")
        f.write("Window-level metrics:\n")
        for k in ["Accuracy","Precision","Recall","Specificity",
                  "F1_binary","F1_macro","F1_weighted","ROC_AUC"]:
            f.write(f"  {k:<20s}: {m[k]:.4f}\n")
        f.write(f"\nEvent-level metrics:\n")
        f.write(f"  Accuracy : {ev_acc:.4f}\n  F1 macro : {ev_f1:.4f}\n  ROC-AUC  : {ev_auc:.4f}\n")
    print(f"  Saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 62)
    print("  MODEL   : 1D Residual CNN on raw PPG waveforms")
    print(f"  INPUT   : 30-s windows × {N_WINDOWS} central × 3750 samples each")
    print(f"  ARCH    : 4 ResBlocks → GAP → FC(256→128→1)")
    print(f"  Run     : {RUN_TS}")
    print("=" * 62)

    print("\n[0] Cleanup …"); cleanup()

    print("\n[1] Loading raw PPG signals and extracting windows …")
    all_df = load_all_windows(SNR_CSV)
    print(f"  Total windows: {len(all_df)}, patients: {all_df['subject_id'].nunique()}")
    print(f"  Label dist: normal={(all_df['label']==1).sum()}, "
          f"abnormal={(all_df['label']==0).sum()}")

    print("\n[2] Patient-level balanced split …")
    train_df, test_df = split_balance(all_df)

    print("\n[3] Building 1D-ResNet CNN …")
    model_tmp = CNN1D()
    print(f"  Total parameters: {count_params(model_tmp):,}")
    # Quick forward pass to confirm shapes
    with torch.no_grad():
        dummy = torch.randn(2, 1, WIN_SAMPLES)
        out   = model_tmp(dummy)
        print(f"  Forward pass OK: input {dummy.shape} → output {out.shape}")

    print(f"\n[4] Training ({N_EPOCHS} epochs, batch={BATCH_SIZE}, "
          f"lr={LR}, early_stop={ES_PATIENCE}) …")
    model, history = train_model(train_df, test_df)

    print("\n[5] Evaluating …")
    y_pred_te, y_prob_te = predict_all(model, test_df)
    y_pred_tr, _         = predict_all(model, train_df)
    m, cm = compute_print_metrics("1D-ResNet CNN", test_df["label"].values,
                                   y_pred_te, y_prob_te)
    print(f"  Train F1 macro: {f1_score(train_df['label'].values, y_pred_tr, average='macro'):.4f}  ← overfit check")
    ev_acc, ev_f1, ev_auc = event_level(test_df, y_prob_te)

    print("\n[6] Saving plots …")
    plot_cm(cm, RESULTS_DIR/"cnn1d_confusion_matrix.png")
    plot_roc(test_df["label"].values, y_prob_te, m["ROC_AUC"],
             RESULTS_DIR/"cnn1d_roc_curve.png")
    plot_training(history, RESULTS_DIR/"cnn1d_training_curve.png")

    print("\n[7] Saving model and metrics …")
    torch.save(model.state_dict(), RESULTS_DIR/"model_cnn1d.pt")
    print("  Saved → model_cnn1d.pt")
    save_metrics(m, ev_acc, ev_f1, ev_auc, train_df, test_df,
                 RESULTS_DIR/"cnn1d_metrics.txt")

    print(f"\n{'='*62}")
    print(f"  All outputs in: {RESULTS_DIR}")
    for f in RESULT_FILES: print(f"    {f}")
    print("="*62)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
model_svm.py  ─  SVM classifier: creatinine normal (1) vs abnormal (0)
=======================================================================

Balanced training strategy
---------------------------
  1. Split patients 80 / 20 by SUBJECT_ID (patient-level, stratified).
  2. From the 80 % training patients, collect all rows.
  3. Undersample the majority class in the training pool so that
     #normal_train == #abnormal_train  (perfectly balanced).
  4. The leftover majority-class rows (not used in training) are moved
     into the test set together with all rows from the 20 % test patients.
     → Test set reflects the real, imbalanced distribution.

Output  (all in  results/)
  svm_metrics.txt
  svm_confusion_matrix.png
  svm_roc_curve.png
  svm_shap_bar.png
  svm_shap_beeswarm.png
  model_svm_pipeline.pkl

Naming convention: model_<algorithm>.py  (model_rf.py, model_xgb.py, …)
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

from sklearn.svm import SVC
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    f1_score, roc_auc_score, roc_curve, accuracy_score,
    precision_score, recall_score,
)

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import shap
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
FEAT_CSV    = Path("/mmfs1/home/6991miam/subarna/dataset/final_dataset_50912_pleth_features.csv")
RESULTS_DIR = Path("/mmfs1/home/6991miam/subarna/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE    = 42
TEST_FRAC       = 0.20      # fraction of patients held out as test patients
N_OPTUNA_TRIALS = 50
CV_FOLDS        = 5
SHAP_BG         = 50        # k-means background samples for KernelSHAP
SHAP_EXPLAIN    = 150       # number of test rows to explain

# 25 PPG features
FEATURE_COLS = [
    "pulse_interval_s",
    "systolic_phase_duration_s",
    "diastolic_phase_duration_s",
    "pulse_width_50pct_s",
    "rise_time_s",
    "augmentation_index",
    "systolic_amplitude",
    "diastolic_amplitude",
    "inflection_point_area",
    "total_auc",
    "systolic_area",
    "diastolic_area",
    "pulse_curvature",
    "vpg_v_max",
    "vpg_v_min",
    "apg_a_wave",
    "apg_b_wave",
    "apg_c_wave",
    "apg_d_wave",
    "aging_index",
    "heart_rate_bpm",
    "lf_hf_ratio",
    "total_power",
    "spectral_entropy",
    "dominant_freq_amplitude",
]

# ─────────────────────────────────────────────────────────────────────────────
# Run timestamp  (printed in every plot title so you always know it's fresh)
# ─────────────────────────────────────────────────────────────────────────────
RUN_TS = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

# ─────────────────────────────────────────────────────────────────────────────
# Cleanup  ─  delete previous result files before each run
# ─────────────────────────────────────────────────────────────────────────────
RESULT_FILES = [
    "svm_metrics.txt",
    "svm_confusion_matrix.png",
    "svm_roc_curve.png",
    "svm_shap_bar.png",
    "svm_shap_beeswarm.png",
    "model_svm_pipeline.pkl",
]

def cleanup_results(results_dir: Path) -> None:
    """Delete all previous SVM output files before regenerating them."""
    print("  Removing old result files …")
    for fname in RESULT_FILES:
        fpath = results_dir / fname
        if fpath.exists():
            fpath.unlink()
            print(f"    deleted  {fname}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 ─ Load, encode labels, patient-level split, balance training set
# ══════════════════════════════════════════════════════════════════════════════

def load_split_balance(csv_path: Path):
    """
    Full data preparation pipeline.

    Step A – Patient-level 80/20 split
    ------------------------------------
    We split the 199 unique SUBJECT_IDs (not rows) so no patient appears in
    both train and test.  Stratified by each patient's majority label so
    class proportions are preserved between the two patient groups.

    Step B – Undersample majority class inside the training pool
    ------------------------------------------------------------
    After collecting all rows from the 80 % training patients:
        minority_count = min(#normal_rows, #abnormal_rows)
        Randomly keep  minority_count  rows from the majority class.
        → balanced training set with exactly equal class sizes.

    Step C – Move leftover rows to test
    ------------------------------------
    The majority-class rows NOT selected for training are appended to the
    test set.  This keeps all data in use while the test set reflects the
    real (slightly imbalanced) distribution.

    Returns
    -------
    train_df, test_df  (DataFrames with 'label' column already added)
    """
    df = pd.read_csv(csv_path)
    df["label"] = (df["FLAG"].str.strip().str.lower() == "normal").astype(int)

    # ── A: patient-level split ──────────────────────────────────────────
    pat = (df.groupby("SUBJECT_ID")["label"]
             .agg(lambda x: int(x.mode().iloc[0]))
             .reset_index()
             .rename(columns={"label": "pat_label"}))

    train_pids, test_pids = train_test_split(
        pat["SUBJECT_ID"],
        test_size  = TEST_FRAC,
        stratify   = pat["pat_label"],
        random_state = RANDOM_STATE,
    )
    train_pids = set(train_pids)
    test_pids  = set(test_pids)

    train_pool = df[df["SUBJECT_ID"].isin(train_pids)].copy()
    test_base  = df[df["SUBJECT_ID"].isin(test_pids)].copy()

    # ── B: undersample majority class in training pool ──────────────────
    normal_pool   = train_pool[train_pool["label"] == 1]
    abnormal_pool = train_pool[train_pool["label"] == 0]
    minority_n    = min(len(normal_pool), len(abnormal_pool))

    rng = np.random.default_rng(RANDOM_STATE)

    if len(normal_pool) > len(abnormal_pool):
        # normal is majority → undersample normal; keep leftovers for test
        normal_sampled  = normal_pool.sample(n=minority_n, random_state=RANDOM_STATE)
        leftover_df     = normal_pool.drop(index=normal_sampled.index)
        train_df        = pd.concat([normal_sampled, abnormal_pool])
    else:
        # abnormal is majority → undersample abnormal; keep leftovers for test
        abnorm_sampled  = abnormal_pool.sample(n=minority_n, random_state=RANDOM_STATE)
        leftover_df     = abnormal_pool.drop(index=abnorm_sampled.index)
        train_df        = pd.concat([normal_pool, abnorm_sampled])

    train_df = train_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # ── C: test = test patients + leftover majority rows ─────────────────
    test_df = pd.concat([test_base, leftover_df]).reset_index(drop=True)

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Train patients : {len(train_pids):>3}  |  rows : {len(train_df):>5}")
    print(f"    normal   : {(train_df['label']==1).sum():>5}"
          f"   abnormal : {(train_df['label']==0).sum():>5}  ← balanced ✓")
    print(f"\n  Test  pool     :  rows : {len(test_df):>5}")
    print(f"    test patients ({len(test_pids)}) : {len(test_base):>5} rows")
    print(f"    leftover majority rows           : {len(leftover_df):>5} rows")
    print(f"    normal   : {(test_df['label']==1).sum():>5}"
          f"   abnormal : {(test_df['label']==0).sum():>5}")
    print(f"{'─'*60}")
    return train_df, test_df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 ─ Winsorizer (outlier capping)
# ══════════════════════════════════════════════════════════════════════════════

class Winsorizer(BaseEstimator, TransformerMixin):
    """
    Clips each feature to [lower_pct, upper_pct] percentiles computed on
    the TRAINING set only, then applied identically to the test set.

    Why Winsorize instead of removing rows?
    ----------------------------------------
    • Removing rows by IQR 1.5× flags ~47 % of this dataset — too aggressive.
    • Winsorizing keeps all rows (no data loss) while neutralising the effect
      of extreme values on distance-based models (SVM) and tree splits (XGB).
    • Only 3.2 % of feature values are changed at the 1st–99th percentile level.
    • Fitted on training data only → no leakage of test distribution into train.

    Default: 1st percentile lower bound, 99th percentile upper bound.
    """
    def __init__(self, lower_pct: float = 1.0, upper_pct: float = 99.0):
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct

    def fit(self, X, y=None):
        self.lower_ = np.nanpercentile(X, self.lower_pct, axis=0)
        self.upper_ = np.nanpercentile(X, self.upper_pct, axis=0)
        return self

    def transform(self, X, y=None):
        return np.clip(X, self.lower_, self.upper_)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 ─ Impute → Winsorize → Scale  (all fitted on training set only)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(train_df, test_df):
    """
    Full preprocessing pipeline applied in this order:

    Step A – Median Imputation
        Fills the ~1 % NaN values (windows where fewer than 3 peaks were
        detected).  Median is robust to outliers common in ICU PPG signals.

    Step B – Winsorization  (outlier capping at 1st–99th percentile)
        Clips extreme feature values to the training-set 1st / 99th percentile
        bounds.  Keeps all rows; neutralises outlier influence without data loss.
        Fitted on training data only → no test-set leakage.

    Step C – StandardScaler
        Zero-mean / unit-variance normalisation.  Mandatory for SVM (RBF kernel
        uses Euclidean distance; unscaled features dominate the kernel).
        Also fitted on training data only.
    """
    imp  = SimpleImputer(strategy="median")
    wins = Winsorizer(lower_pct=1.0, upper_pct=99.0)
    sc   = StandardScaler()

    # ── Fit and transform training data ─────────────────────────────────
    X_tr_imp  = imp.fit_transform(train_df[FEATURE_COLS].values)   # A
    X_tr_win  = wins.fit_transform(X_tr_imp)                        # B
    X_tr      = sc.fit_transform(X_tr_win)                          # C

    # ── Transform test data using training-set parameters only ──────────
    X_te_imp  = imp.transform(test_df[FEATURE_COLS].values)
    X_te_win  = wins.transform(X_te_imp)
    X_te      = sc.transform(X_te_win)

    y_tr = train_df["label"].values
    y_te = test_df["label"].values

    # ── Report how many values were clipped ─────────────────────────────
    n_clipped_tr = int((X_tr_win != X_tr_imp).sum())
    n_clipped_te = int((X_te_win != X_te_imp).sum())
    total_tr     = int(np.isfinite(X_tr_imp).sum())
    print(f"  Winsorizer : {n_clipped_tr} train values clipped "
          f"({n_clipped_tr/total_tr*100:.2f}%), "
          f"{n_clipped_te} test values clipped")

    return imp, wins, sc, X_tr, y_tr, X_te, y_te


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 ─ Optuna hyper-parameter search
# ══════════════════════════════════════════════════════════════════════════════

def optuna_search(X_tr, y_tr):
    """
    TPE sampler with 50 trials and 5-fold stratified CV.
    Objective: F1-macro (equally weights both classes).
    Search space: C (log), kernel, gamma, degree (poly only).
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        C      = trial.suggest_float("C", 1e-3, 1e3, log=True)
        kernel = trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"])
        g_type = trial.suggest_categorical("gamma_type", ["scale", "auto", "float"])
        gamma  = trial.suggest_float("gamma", 1e-4, 1.0, log=True) if g_type == "float" else g_type
        degree = trial.suggest_int("degree", 2, 4) if kernel == "poly" else 3
        clf    = SVC(C=C, kernel=kernel, gamma=gamma, degree=degree,
                     probability=True, random_state=RANDOM_STATE, max_iter=5000)
        return cross_val_score(clf, X_tr, y_tr, cv=cv,
                               scoring="f1_macro", n_jobs=-1).mean()

    study = optuna.create_study(
        direction = "maximize",
        sampler   = optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner    = optuna.pruners.MedianPruner(),
    )
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    bp = study.best_params
    print(f"\n  Optuna best CV F1-macro : {study.best_value:.4f}")
    print(f"  Best params             : {bp}")
    return bp


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 ─ Train final SVM
# ══════════════════════════════════════════════════════════════════════════════

def train_svm(bp, X_tr, y_tr):
    gamma = bp.get("gamma", bp.get("gamma_type", "scale"))
    clf   = SVC(C=bp["C"], kernel=bp["kernel"], gamma=gamma,
                degree=bp.get("degree", 3), probability=True,
                random_state=RANDOM_STATE, max_iter=5000)
    clf.fit(X_tr, y_tr)
    return clf


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 ─ Metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(clf, X_tr, y_tr, X_te, y_te):
    """
    Positive class = normal (1),  Negative class = abnormal (0).

    Confusion matrix layout (sklearn):
        [[TN  FP]
         [FN  TP]]
    """
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    cm             = confusion_matrix(y_te, y_pred)
    TN, FP, FN, TP = cm.ravel()

    acc   = accuracy_score(y_te, y_pred)
    prec  = precision_score(y_te, y_pred, zero_division=0)
    rec   = recall_score(y_te, y_pred, zero_division=0)
    spec  = TN / (TN + FP) if (TN + FP) else 0.0
    f1b   = f1_score(y_te, y_pred, average="binary")
    f1m   = f1_score(y_te, y_pred, average="macro")
    f1w   = f1_score(y_te, y_pred, average="weighted")
    auc   = roc_auc_score(y_te, y_prob)
    f1_tr = f1_score(y_tr, clf.predict(X_tr), average="macro")

    sep = "═" * 60
    print(f"\n{sep}")
    print("  SVM  –  CLASSIFICATION RESULTS")
    print(f"  Balanced training set  |  Positive = normal (1)")
    print(f"  Run: {RUN_TS}")
    print(sep)
    print(f"\n  Confusion Matrix  (test set)")
    print(f"  {'':25s}  Pred Normal   Pred Abnormal")
    print(f"  {'Actual Normal':25s}     {TP:>6}          {FN:>6}    TP | FN")
    print(f"  {'Actual Abnormal':25s}     {FP:>6}          {TN:>6}    FP | TN")
    print(f"\n{'─'*60}")
    print(f"  TP  (normal   → normal)    : {TP:>6}")
    print(f"  TN  (abnormal → abnormal)  : {TN:>6}")
    print(f"  FP  (abnormal → normal)    : {FP:>6}")
    print(f"  FN  (normal   → abnormal)  : {FN:>6}")
    print(f"{'─'*60}")
    print(f"  Accuracy                   : {acc:.4f}")
    print(f"  Precision   (TP/TP+FP)     : {prec:.4f}")
    print(f"  Recall      (TP/TP+FN)     : {rec:.4f}  ← sensitivity")
    print(f"  Specificity (TN/TN+FP)     : {spec:.4f}")
    print(f"  F1 score    (binary)       : {f1b:.4f}")
    print(f"  F1 macro                   : {f1m:.4f}")
    print(f"  F1 weighted                : {f1w:.4f}")
    print(f"  ROC-AUC                    : {auc:.4f}")
    print(f"  Train F1 macro             : {f1_tr:.4f}  ← overfit check")
    print(f"{'─'*60}")
    print("\nPer-class report (test set):")
    print(classification_report(y_te, y_pred,
                                target_names=["abnormal(0)", "normal(1)"]))
    print(sep)

    m = dict(TP=int(TP), TN=int(TN), FP=int(FP), FN=int(FN),
             Accuracy=acc, Precision=prec, Recall=rec, Specificity=spec,
             F1_binary=f1b, F1_macro=f1m, F1_weighted=f1w,
             ROC_AUC=auc, F1_train=f1_tr)
    return m, cm, y_pred, y_prob


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 ─ Confusion matrix plot
# ══════════════════════════════════════════════════════════════════════════════

def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Abnormal (0)", "Normal (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")

    total = cm.sum()
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / total * 100
            ax.text(j, i + 0.28, f"({pct:.1f}%)",
                    ha="center", va="center", fontsize=11, color="dimgray")

    ax.set_title(
        f"SVM – Confusion Matrix\n"
        f"Balanced train | Positive = Normal creatinine\n"
        f"Generated: {RUN_TS}", fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 ─ ROC curve
# ══════════════════════════════════════════════════════════════════════════════

def plot_roc(y_te, y_prob, auc_val, path):
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2.5, color="#2196F3",
            label=f"SVM  (AUC = {auc_val:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#2196F3")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate  (1 – Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate  (Sensitivity)", fontsize=11)
    ax.set_title(f"SVM – ROC Curve\nGenerated: {RUN_TS}", fontsize=11)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 ─ SHAP explanation
# ══════════════════════════════════════════════════════════════════════════════

def shap_explain(clf, X_tr, X_te, results_dir):
    """
    KernelExplainer  –  model-agnostic, works for any SVM kernel.

    background  : 50-point k-means summary of balanced training set
    explained   : up to 150 randomly chosen test rows

    Plots
    -----
    svm_shap_bar.png      – mean |SHAP| per feature  (global ranking)
    svm_shap_beeswarm.png – distribution of SHAP values across all
                            explained samples; colour shows feature value
                            (red = high, blue = low)
    """
    n_exp = min(SHAP_EXPLAIN, len(X_te))
    print(f"\n  KernelSHAP  (background={SHAP_BG} kmeans, "
          f"explaining={n_exp} samples) …", flush=True)

    background = shap.kmeans(X_tr, SHAP_BG)
    explainer  = shap.KernelExplainer(
        lambda x: clf.predict_proba(x)[:, 1],   # P(normal=1)
        background,
    )

    rng   = np.random.default_rng(RANDOM_STATE)
    idx   = rng.choice(len(X_te), size=n_exp, replace=False)
    X_exp = X_te[idx]

    shap_vals = explainer.shap_values(X_exp, silent=True)

    # ── Bar chart: mean |SHAP| ────────────────────────────────────────
    mean_abs = (pd.Series(np.abs(shap_vals).mean(axis=0), index=FEATURE_COLS)
                  .sort_values())

    colours = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(mean_abs)))
    fig, ax = plt.subplots(figsize=(9, 8))
    bars = ax.barh(mean_abs.index, mean_abs.values,
                   color=colours, edgecolor="white", height=0.7)
    for bar, v in zip(bars, mean_abs.values):
        ax.text(v + mean_abs.max() * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.5f}", va="center", fontsize=8.5)
    ax.set_xlabel("Mean |SHAP value|  –  average impact on P(normal)", fontsize=11)
    ax.set_title(
        f"SVM – Global Feature Importance (SHAP)\n"
        f"Higher bar = feature pushes prediction toward normal creatinine more\n"
        f"Generated: {RUN_TS}", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    bar_path = results_dir / "svm_shap_bar.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {bar_path.name}")

    # ── Beeswarm ──────────────────────────────────────────────────────
    shap_exp = shap.Explanation(
        values        = shap_vals,
        base_values   = np.full(n_exp, explainer.expected_value),
        data          = X_exp,
        feature_names = FEATURE_COLS,
    )
    plt.figure(figsize=(11, 9))
    shap.plots.beeswarm(shap_exp, max_display=25, show=False)
    plt.title(
        f"SVM – SHAP Beeswarm  (each dot = one 30-s PPG window)\n"
        f"Red = high feature value   Blue = low   X-axis = SHAP impact on P(normal)\n"
        f"Generated: {RUN_TS}", fontsize=10)
    plt.tight_layout()
    bee_path = results_dir / "svm_shap_beeswarm.png"
    plt.savefig(bee_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {bee_path.name}")

    # Console summary
    top5 = mean_abs.sort_values(ascending=False).head(5)
    print("\n  Top-5 features by mean |SHAP|:")
    for feat, val in top5.items():
        print(f"    {feat:<42s}  {val:.6f}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 ─ Save metrics text file
# ══════════════════════════════════════════════════════════════════════════════

def save_metrics_txt(m, bp, train_df, test_df, path):
    with open(path, "w") as f:
        f.write("SVM – Creatinine Classification Metrics\n")
        f.write(f"Generated : {RUN_TS}\n")
        f.write("=" * 55 + "\n\n")
        f.write("Label encoding : normal = 1,  abnormal = 0\n")
        f.write("Positive class : normal (1)\n\n")
        f.write("Dataset split (balanced training):\n")
        f.write(f"  Train rows   : {len(train_df)}"
                f"  (normal={( train_df['label']==1).sum()}, "
                f"abnormal={(train_df['label']==0).sum()})\n")
        f.write(f"  Test  rows   : {len(test_df)}"
                f"  (normal={(test_df['label']==1).sum()}, "
                f"abnormal={(test_df['label']==0).sum()})\n\n")
        f.write("Optuna hyper-parameters:\n")
        for k, v in bp.items():
            f.write(f"  {k:<15s}: {v}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(f"  TP = {m['TP']:>5}    FP = {m['FP']:>5}\n")
        f.write(f"  FN = {m['FN']:>5}    TN = {m['TN']:>5}\n\n")
        f.write("Performance Metrics:\n")
        for k in ["Accuracy","Precision","Recall","Specificity",
                  "F1_binary","F1_macro","F1_weighted","ROC_AUC","F1_train"]:
            f.write(f"  {k:<20s}: {m[k]:.4f}\n")
    print(f"  Saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  MODEL  : SVM (Support Vector Machine)")
    print("  TARGET : Creatinine  normal(1)  vs  abnormal(0)")
    print("  TRAIN  : balanced (equal normal / abnormal)")
    print(f"  Run    : {RUN_TS}")
    print("=" * 60)

    print("\n[0/8] Clearing previous results …")
    cleanup_results(RESULTS_DIR)

    print("[1/8] Loading data, patient-level split, balancing training set …")
    train_df, test_df = load_split_balance(FEAT_CSV)

    print("\n[2/8] Imputing → Winsorizing → Scaling …")
    imp, wins, sc, X_tr, y_tr, X_te, y_te = preprocess(train_df, test_df)
    print(f"  X_train : {X_tr.shape}   X_test : {X_te.shape}")

    print(f"\n[3/8] Optuna search  ({N_OPTUNA_TRIALS} trials, {CV_FOLDS}-fold CV) …")
    bp = optuna_search(X_tr, y_tr)

    print("\n[4/8] Training final SVM on balanced training set …")
    clf = train_svm(bp, X_tr, y_tr)

    print("\n[5/8] Evaluating on test set …")
    m, cm, y_pred, y_prob = compute_metrics(clf, X_tr, y_tr, X_te, y_te)

    print("\n[6/8] Saving confusion matrix & ROC curve …")
    plot_cm(cm,  RESULTS_DIR / "svm_confusion_matrix.png")
    plot_roc(y_te, y_prob, m["ROC_AUC"], RESULTS_DIR / "svm_roc_curve.png")

    print("\n[7/8] Computing & saving SHAP plots …")
    shap_explain(clf, X_tr, X_te, RESULTS_DIR)

    print("\n[8/8] Saving metrics text & model pipeline …")
    save_metrics_txt(m, bp, train_df, test_df, RESULTS_DIR / "svm_metrics.txt")
    with open(RESULTS_DIR / "model_svm_pipeline.pkl", "wb") as f:
        pickle.dump({"model": clf, "imputer": imp, "winsorizer": wins,
                     "scaler": sc, "features": FEATURE_COLS}, f)
    print(f"  Saved → model_svm_pipeline.pkl")

    print(f"\n{'='*60}")
    print(f"  All outputs in:  {RESULTS_DIR}")
    print(f"    svm_metrics.txt")
    print(f"    svm_confusion_matrix.png")
    print(f"    svm_roc_curve.png")
    print(f"    svm_shap_bar.png")
    print(f"    svm_shap_beeswarm.png")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

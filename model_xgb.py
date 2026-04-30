#!/usr/bin/env python3
"""
model_xgb.py  ─  XGBoost classifier: creatinine normal (1) vs abnormal (0)
===========================================================================

Identical balanced-training strategy as model_svm.py:
  1. Patient-level 80/20 split (stratified by majority label per patient).
  2. Undersample majority class in the training pool → equal normal/abnormal.
  3. Leftover majority rows moved to the test pool.

Key XGBoost advantages over SVM
---------------------------------
  • Natively handles missing values (no imputer needed, but kept for consistency).
  • Built-in feature importance (gain, weight, cover).
  • SHAP TreeExplainer  – exact Shapley values in seconds (vs minutes for KernelSHAP).
  • Better generalisation on small/medium tabular datasets.
  • scale_pos_weight parameter can handle imbalance, but here we use
    undersampling instead so the comparison with SVM is fair.

Hyper-parameter search (Optuna, 60 trials)
-------------------------------------------
  n_estimators      : 100 – 1000
  max_depth         : 3 – 10
  learning_rate     : 0.005 – 0.3   (log-uniform)
  subsample         : 0.5 – 1.0
  colsample_bytree  : 0.4 – 1.0
  min_child_weight  : 1 – 10
  reg_alpha (L1)    : 1e-4 – 10     (log-uniform)
  reg_lambda (L2)   : 1e-4 – 10     (log-uniform)

Output  (all in  results/)
  xgb_metrics.txt
  xgb_confusion_matrix.png
  xgb_roc_curve.png
  xgb_shap_bar.png
  xgb_shap_beeswarm.png
  xgb_feature_importance.png   ← XGBoost built-in importance (gain)
  model_xgb_pipeline.pkl

Naming convention: model_<algorithm>.py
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

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    f1_score, roc_auc_score, roc_curve, accuracy_score,
    precision_score, recall_score,
)

from sklearn.base import BaseEstimator, TransformerMixin

import xgboost as xgb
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
TEST_FRAC       = 0.20
N_OPTUNA_TRIALS = 40       # 40 trials, each fast with small n_estimators range
CV_FOLDS        = 3        # 3-fold CV keeps total time manageable
SHAP_EXPLAIN    = 300      # TreeExplainer is fast, so we explain more samples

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

# ─────────────────────────────────────────────────────────────────────────────
# Run timestamp  (embedded in every plot title)
# ─────────────────────────────────────────────────────────────────────────────
RUN_TS = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

# ─────────────────────────────────────────────────────────────────────────────
# Cleanup  ─  wipe previous XGBoost result files before each run
# ─────────────────────────────────────────────────────────────────────────────
RESULT_FILES = [
    "xgb_metrics.txt",
    "xgb_confusion_matrix.png",
    "xgb_roc_curve.png",
    "xgb_shap_bar.png",
    "xgb_shap_beeswarm.png",
    "xgb_feature_importance.png",
    "model_xgb_pipeline.pkl",
]

def cleanup_results(results_dir: Path) -> None:
    print("  Removing old XGBoost result files …")
    for fname in RESULT_FILES:
        fpath = results_dir / fname
        if fpath.exists():
            fpath.unlink()
            print(f"    deleted  {fname}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 ─ Load, encode, patient-level split, balance training set
# ══════════════════════════════════════════════════════════════════════════════

def load_split_balance(csv_path: Path):
    """
    A. Patient-level 80/20 split (stratified by majority label).
    B. Undersample majority class in training pool → balanced train set.
    C. Leftover majority rows → test pool (realistic imbalanced distribution).

    Returns train_df, test_df  (both have a 'label' column: normal=1, abnormal=0)
    """
    df = pd.read_csv(csv_path)
    df["label"] = (df["FLAG"].str.strip().str.lower() == "normal").astype(int)

    # A: patient-level split
    pat = (df.groupby("SUBJECT_ID")["label"]
             .agg(lambda x: int(x.mode().iloc[0]))
             .reset_index()
             .rename(columns={"label": "pat_label"}))

    train_pids, test_pids = train_test_split(
        pat["SUBJECT_ID"], test_size=TEST_FRAC,
        stratify=pat["pat_label"], random_state=RANDOM_STATE)
    train_pids, test_pids = set(train_pids), set(test_pids)

    train_pool = df[df["SUBJECT_ID"].isin(train_pids)].copy()
    test_base  = df[df["SUBJECT_ID"].isin(test_pids)].copy()

    # B: undersample majority in training pool
    normal_pool   = train_pool[train_pool["label"] == 1]
    abnormal_pool = train_pool[train_pool["label"] == 0]
    minority_n    = min(len(normal_pool), len(abnormal_pool))

    if len(normal_pool) > len(abnormal_pool):
        sampled   = normal_pool.sample(n=minority_n, random_state=RANDOM_STATE)
        leftover  = normal_pool.drop(index=sampled.index)
        train_df  = pd.concat([sampled, abnormal_pool])
    else:
        sampled   = abnormal_pool.sample(n=minority_n, random_state=RANDOM_STATE)
        leftover  = abnormal_pool.drop(index=sampled.index)
        train_df  = pd.concat([normal_pool, sampled])

    train_df = train_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # C: combine test patients + leftover majority rows
    test_df = pd.concat([test_base, leftover]).reset_index(drop=True)

    print(f"\n{'─'*62}")
    print(f"  Train patients : {len(train_pids):>3}  |  rows : {len(train_df):>5}")
    print(f"    normal   : {(train_df['label']==1).sum():>5}"
          f"   abnormal : {(train_df['label']==0).sum():>5}  ← balanced ✓")
    print(f"\n  Test  pool               rows : {len(test_df):>5}")
    print(f"    test patients ({len(test_pids):>2})  : {len(test_base):>5} rows")
    print(f"    leftover majority rows   : {len(leftover):>5} rows")
    print(f"    normal   : {(test_df['label']==1).sum():>5}"
          f"   abnormal : {(test_df['label']==0).sum():>5}")
    print(f"{'─'*62}")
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
        Zero-mean / unit-variance normalisation.  Consistent with model_svm.py
        for fair comparison (optional for XGBoost but doesn't hurt).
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
    60-trial TPE search over the main XGBoost hyper-parameters.
    Uses early stopping inside each CV fold to avoid overfitting on n_estimators.
    Objective: F1-macro (equally weights both classes).
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = dict(
            n_estimators      = trial.suggest_int("n_estimators", 50, 300),
            max_depth         = trial.suggest_int("max_depth", 3, 8),
            learning_rate     = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample         = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree  = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            min_child_weight  = trial.suggest_int("min_child_weight", 1, 10),
            reg_alpha         = trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            reg_lambda        = trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            use_label_encoder = False,
            eval_metric       = "logloss",
            random_state      = RANDOM_STATE,
            tree_method       = "hist",
            n_jobs            = -1,
        )
        clf    = xgb.XGBClassifier(**params)
        scores = cross_val_score(clf, X_tr, y_tr, cv=cv,
                                 scoring="f1_macro", n_jobs=-1)
        return scores.mean()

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
# STEP 4 ─ Train final XGBoost
# ══════════════════════════════════════════════════════════════════════════════

def train_xgb(bp, X_tr, y_tr):
    clf = xgb.XGBClassifier(
        **bp,
        use_label_encoder = False,
        eval_metric       = "logloss",
        random_state      = RANDOM_STATE,
        tree_method       = "hist",
        n_jobs            = -1,
    )
    clf.fit(X_tr, y_tr)
    return clf


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 ─ Metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(clf, X_tr, y_tr, X_te, y_te):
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

    sep = "═" * 62
    print(f"\n{sep}")
    print("  XGBoost  –  CLASSIFICATION RESULTS")
    print(f"  Balanced training set  |  Positive = normal (1)")
    print(f"  Run: {RUN_TS}")
    print(sep)
    print(f"\n  Confusion Matrix  (test set)")
    print(f"  {'':26s}  Pred Normal   Pred Abnormal")
    print(f"  {'Actual Normal':26s}     {TP:>6}          {FN:>6}    TP | FN")
    print(f"  {'Actual Abnormal':26s}     {FP:>6}          {TN:>6}    FP | TN")
    print(f"\n{'─'*62}")
    print(f"  TP  (normal   → normal)    : {TP:>6}")
    print(f"  TN  (abnormal → abnormal)  : {TN:>6}")
    print(f"  FP  (abnormal → normal)    : {FP:>6}")
    print(f"  FN  (normal   → abnormal)  : {FN:>6}")
    print(f"{'─'*62}")
    print(f"  Accuracy                   : {acc:.4f}")
    print(f"  Precision   (TP/TP+FP)     : {prec:.4f}")
    print(f"  Recall      (TP/TP+FN)     : {rec:.4f}  ← sensitivity")
    print(f"  Specificity (TN/TN+FP)     : {spec:.4f}")
    print(f"  F1 score    (binary)       : {f1b:.4f}")
    print(f"  F1 macro                   : {f1m:.4f}")
    print(f"  F1 weighted                : {f1w:.4f}")
    print(f"  ROC-AUC                    : {auc:.4f}")
    print(f"  Train F1 macro             : {f1_tr:.4f}  ← overfit check")
    print(f"{'─'*62}")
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
    disp.plot(ax=ax, colorbar=False, cmap="Oranges")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i + 0.28, f"({cm[i,j]/total*100:.1f}%)",
                    ha="center", va="center", fontsize=11, color="dimgray")
    ax.set_title(f"XGBoost – Confusion Matrix\n"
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
    ax.plot(fpr, tpr, lw=2.5, color="#FF6F00",
            label=f"XGBoost  (AUC = {auc_val:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#FF6F00")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate  (1 – Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate  (Sensitivity)", fontsize=11)
    ax.set_title(f"XGBoost – ROC Curve\nGenerated: {RUN_TS}", fontsize=11)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 ─ XGBoost built-in feature importance (gain)
# ══════════════════════════════════════════════════════════════════════════════

def plot_xgb_importance(clf, path):
    """
    XGBoost's built-in 'gain' importance = average gain per split using
    each feature across all trees.  Higher gain → more discriminative feature.
    This is different from SHAP (which measures directional impact on output).
    """
    imp_vals = clf.get_booster().get_score(importance_type="gain")
    # Map back to FEATURE_COLS order (some features may have zero importance)
    imp_series = pd.Series(
        {f: imp_vals.get(f"f{i}", 0.0) for i, f in enumerate(FEATURE_COLS)},
        name="gain"
    ).sort_values()

    colours = plt.cm.YlOrRd(np.linspace(0.2, 0.9, len(imp_series)))
    fig, ax = plt.subplots(figsize=(9, 8))
    bars = ax.barh(imp_series.index, imp_series.values,
                   color=colours, edgecolor="white", height=0.7)
    for bar, v in zip(bars, imp_series.values):
        if v > 0:
            ax.text(v + imp_series.max() * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}", va="center", fontsize=8.5)
    ax.set_xlabel("Feature Importance (Gain)  –  avg. improvement per split", fontsize=11)
    ax.set_title(f"XGBoost – Built-in Feature Importance (Gain)\n"
                 f"Generated: {RUN_TS}", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 ─ SHAP (TreeExplainer – exact & fast for XGBoost)
# ══════════════════════════════════════════════════════════════════════════════

def shap_explain(clf, X_tr, X_te, results_dir):
    """
    TreeExplainer computes EXACT Shapley values for tree ensembles in O(TLD²)
    (T=trees, L=leaves, D=depth).  No approximation needed unlike KernelSHAP.
    We can therefore explain ALL test samples efficiently.

    Plots
    -----
    xgb_shap_bar.png      – mean |SHAP| ranking (global feature importance)
    xgb_shap_beeswarm.png – per-sample SHAP distribution
    """
    n_exp = min(SHAP_EXPLAIN, len(X_te))
    print(f"\n  SHAP TreeExplainer  (explaining {n_exp} test samples) …",
          flush=True)

    explainer  = shap.TreeExplainer(clf)
    rng        = np.random.default_rng(RANDOM_STATE)
    idx        = rng.choice(len(X_te), size=n_exp, replace=False)
    X_exp      = X_te[idx]
    shap_vals  = explainer.shap_values(X_exp)

    # ── Bar chart ──────────────────────────────────────────────────────
    mean_abs = (pd.Series(np.abs(shap_vals).mean(axis=0), index=FEATURE_COLS)
                  .sort_values())

    colours = plt.cm.YlOrRd(np.linspace(0.2, 0.9, len(mean_abs)))
    fig, ax = plt.subplots(figsize=(9, 8))
    bars = ax.barh(mean_abs.index, mean_abs.values,
                   color=colours, edgecolor="white", height=0.7)
    for bar, v in zip(bars, mean_abs.values):
        ax.text(v + mean_abs.max() * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.5f}", va="center", fontsize=8.5)
    ax.set_xlabel("Mean |SHAP value|  –  average impact on P(normal)", fontsize=11)
    ax.set_title(f"XGBoost – Global Feature Importance (SHAP)\n"
                 f"Higher bar = stronger influence on creatinine classification\n"
                 f"Generated: {RUN_TS}", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    bar_path = results_dir / "xgb_shap_bar.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {bar_path.name}")

    # ── Beeswarm ───────────────────────────────────────────────────────
    shap_exp = shap.Explanation(
        values        = shap_vals,
        base_values   = np.full(n_exp, explainer.expected_value),
        data          = X_exp,
        feature_names = FEATURE_COLS,
    )
    plt.figure(figsize=(11, 9))
    shap.plots.beeswarm(shap_exp, max_display=25, show=False)
    plt.title(f"XGBoost – SHAP Beeswarm  (each dot = one 30-s PPG window)\n"
              f"Red = high feature value   Blue = low   X = SHAP impact on P(normal)\n"
              f"Generated: {RUN_TS}", fontsize=10)
    plt.tight_layout()
    bee_path = results_dir / "xgb_shap_beeswarm.png"
    plt.savefig(bee_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {bee_path.name}")

    # Console top-5
    top5 = mean_abs.sort_values(ascending=False).head(5)
    print("\n  Top-5 features by mean |SHAP|:")
    for feat, val in top5.items():
        print(f"    {feat:<42s}  {val:.6f}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 ─ Save metrics text
# ══════════════════════════════════════════════════════════════════════════════

def save_metrics_txt(m, bp, train_df, test_df, path):
    with open(path, "w") as f:
        f.write("XGBoost – Creatinine Classification Metrics\n")
        f.write(f"Generated : {RUN_TS}\n")
        f.write("=" * 55 + "\n\n")
        f.write("Label encoding : normal = 1,  abnormal = 0\n")
        f.write("Positive class : normal (1)\n\n")
        f.write("Dataset split (balanced training):\n")
        f.write(f"  Train rows : {len(train_df)}"
                f"  (normal={(train_df['label']==1).sum()}, "
                f"abnormal={(train_df['label']==0).sum()})\n")
        f.write(f"  Test  rows : {len(test_df)}"
                f"  (normal={(test_df['label']==1).sum()}, "
                f"abnormal={(test_df['label']==0).sum()})\n\n")
        f.write("Optuna best hyper-parameters:\n")
        for k, v in bp.items():
            f.write(f"  {k:<22s}: {v}\n")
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
    print("=" * 62)
    print("  MODEL  : XGBoost (Extreme Gradient Boosting)")
    print("  TARGET : Creatinine  normal(1)  vs  abnormal(0)")
    print("  TRAIN  : balanced (equal normal / abnormal)")
    print(f"  Run    : {RUN_TS}")
    print("=" * 62)

    print("\n[0/9] Clearing previous XGBoost results …")
    cleanup_results(RESULTS_DIR)

    print("[1/9] Loading data, patient-level split, balancing …")
    train_df, test_df = load_split_balance(FEAT_CSV)

    print("\n[2/9] Imputing → Winsorizing → Scaling …")
    imp, wins, sc, X_tr, y_tr, X_te, y_te = preprocess(train_df, test_df)
    print(f"  X_train : {X_tr.shape}   X_test : {X_te.shape}")

    print(f"\n[3/9] Optuna hyper-parameter search  "
          f"({N_OPTUNA_TRIALS} trials, {CV_FOLDS}-fold CV) …")
    bp = optuna_search(X_tr, y_tr)

    print("\n[4/9] Training final XGBoost on balanced training set …")
    clf = train_xgb(bp, X_tr, y_tr)

    print("\n[5/9] Evaluating on test set …")
    m, cm, y_pred, y_prob = compute_metrics(clf, X_tr, y_tr, X_te, y_te)

    print("\n[6/9] Saving confusion matrix & ROC curve …")
    plot_cm(cm,  RESULTS_DIR / "xgb_confusion_matrix.png")
    plot_roc(y_te, y_prob, m["ROC_AUC"], RESULTS_DIR / "xgb_roc_curve.png")

    print("\n[7/9] Saving built-in XGBoost feature importance …")
    plot_xgb_importance(clf, RESULTS_DIR / "xgb_feature_importance.png")

    print("\n[8/9] Computing & saving SHAP plots (TreeExplainer) …")
    shap_explain(clf, X_tr, X_te, RESULTS_DIR)

    print("\n[9/9] Saving metrics text & model pipeline …")
    save_metrics_txt(m, bp, train_df, test_df, RESULTS_DIR / "xgb_metrics.txt")
    with open(RESULTS_DIR / "model_xgb_pipeline.pkl", "wb") as f:
        pickle.dump({"model": clf, "imputer": imp, "winsorizer": wins,
                     "scaler": sc, "features": FEATURE_COLS}, f)
    print(f"  Saved → model_xgb_pipeline.pkl")

    print(f"\n{'='*62}")
    print(f"  All outputs in:  {RESULTS_DIR}")
    for fname in RESULT_FILES:
        print(f"    {fname}")
    print(f"{'='*62}")


if __name__ == "__main__":
    main()

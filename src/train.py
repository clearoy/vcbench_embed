"""
train.py — Train LightGBM classifier on sentence embeddings, optimise for F0.5.

Steps:
  1. Load public embeddings + labels
  2. PCA(150) to reduce overfitting risk
  3. 5-fold stratified CV → OOF predictions → best threshold for F0.5
  4. Retrain on full public set with that threshold
  5. Save model, PCA, threshold, and val results
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.metrics import fbeta_score, precision_score, recall_score
from lightgbm import LGBMClassifier
import warnings

warnings.filterwarnings("ignore")

BASE         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUBLIC_CSV   = os.path.join(BASE, "vcbench_final_public_-_vcbench_final_public.csv")
PUBLIC_EMB   = os.path.join(BASE, "data", "public_embeddings.npy")
MODEL_PATH   = os.path.join(BASE, "models", "lgbm_model.pkl")
PCA_PATH     = os.path.join(BASE, "models", "pca.pkl")
CONFIG_PATH  = os.path.join(BASE, "models", "config.pkl")
RESULTS_PATH = os.path.join(BASE, "results_val.txt")

PCA_COMPONENTS = 150
N_FOLDS        = 5
RANDOM_STATE   = 42

LGBM_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.02,
    max_depth=5,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=-1,
)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Sweep thresholds 0.05–0.95 and return (best_threshold, best_F0.5)."""
    best_t, best_f05 = 0.5, 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob >= t).astype(int)
        if y_pred.sum() == 0:
            continue
        score = float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0))
        if score > best_f05:
            best_f05 = score
            best_t = t
    return round(float(best_t), 2), round(best_f05, 4)


def train():
    # ── Load ─────────────────────────────────────────────────────────────────
    df    = pd.read_csv(PUBLIC_CSV)
    X_raw = np.load(PUBLIC_EMB)
    y     = df["success"].values.astype(int)
    print(f"Public: {X_raw.shape}  positives={y.sum()}/{len(y)} ({y.mean()*100:.1f}%)")

    # ── PCA ──────────────────────────────────────────────────────────────────
    print(f"\nFitting PCA({PCA_COMPONENTS})...")
    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
    X   = pca.fit_transform(X_raw)
    print(f"  Explained variance: {pca.explained_variance_ratio_.sum():.3f}")
    joblib.dump(pca, PCA_PATH)

    # ── 5-Fold CV ────────────────────────────────────────────────────────────
    skf       = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y))
    fold_thresholds, fold_f05s = [], []

    print(f"\n=== {N_FOLDS}-Fold Stratified CV ===")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        model = LGBMClassifier(**LGBM_PARAMS)
        model.fit(X[tr_idx], y[tr_idx])
        probs = model.predict_proba(X[val_idx])[:, 1]
        oof_probs[val_idx] = probs

        t, f = find_best_threshold(y[val_idx], probs)
        fold_thresholds.append(t)
        fold_f05s.append(f)
        p = precision_score(y[val_idx], (probs >= t).astype(int), zero_division=0)
        r = recall_score(y[val_idx],   (probs >= t).astype(int), zero_division=0)
        print(f"  Fold {fold+1}: threshold={t:.2f}  F0.5={f:.4f}  P={p:.3f}  R={r:.3f}")

    # ── Threshold selection ───────────────────────────────────────────────────
    oof_t, oof_f = find_best_threshold(y, oof_probs)
    med_t        = round(float(np.median(fold_thresholds)), 2)

    # Use whichever gives higher OOF F0.5
    score_oof = float(fbeta_score(y, (oof_probs >= oof_t).astype(int),  beta=0.5, zero_division=0))
    score_med = float(fbeta_score(y, (oof_probs >= med_t).astype(int),  beta=0.5, zero_division=0))
    final_t   = oof_t if score_oof >= score_med else med_t
    print(f"\nOOF threshold={oof_t} → F0.5={score_oof:.4f}")
    print(f"Median threshold={med_t} → F0.5={score_med:.4f}")
    print(f"Selected threshold: {final_t}")
    print(f"Per-fold F0.5: mean={np.mean(fold_f05s):.4f}  std={np.std(fold_f05s):.4f}")

    # ── Retrain on full public set ────────────────────────────────────────────
    print(f"\n=== Retraining on full public set ===")
    final_model = LGBMClassifier(**LGBM_PARAMS)
    final_model.fit(X, y)
    joblib.dump(final_model, MODEL_PATH)
    joblib.dump({"threshold": final_t}, CONFIG_PATH)
    print(f"  Saved model -> {MODEL_PATH}")
    print(f"  Saved config -> {CONFIG_PATH}")

    # ── Final OOF report ──────────────────────────────────────────────────────
    oof_pred   = (oof_probs >= final_t).astype(int)
    final_prec = precision_score(y, oof_pred, zero_division=0)
    final_rec  = recall_score(y, oof_pred, zero_division=0)
    final_f05  = fbeta_score(y, oof_pred, beta=0.5, zero_division=0)

    lines = [
        "=== Validation Results (OOF) ===",
        f"Threshold: {final_t}",
        f"Precision: {final_prec:.4f}",
        f"Recall:    {final_rec:.4f}",
        f"F0.5:      {final_f05:.4f}",
        "",
        f"Per-fold F0.5: {[round(v,4) for v in fold_f05s]}",
        f"Mean: {np.mean(fold_f05s):.4f}  Std: {np.std(fold_f05s):.4f}",
    ]
    with open(RESULTS_PATH, "w") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines))
    print(f"\nVal results saved -> {RESULTS_PATH}")

    return final_t


if __name__ == "__main__":
    train()

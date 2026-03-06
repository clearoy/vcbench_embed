"""
evaluate.py — Evaluate trained LGBM on private (test) set.

Outputs:
  - results_test.txt        : summary metrics (F0.5, P, R)
  - predictions_private.csv : per-row predictions with probability and threshold flag
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import fbeta_score, precision_score, recall_score, classification_report

BASE         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIVATE_CSV  = os.path.join(BASE, "vcbench_final_private_-_vcbench_final_private.csv")
PRIVATE_EMB  = os.path.join(BASE, "data", "private_embeddings.npy")
MODEL_PATH   = os.path.join(BASE, "models", "lgbm_model.pkl")
PCA_PATH     = os.path.join(BASE, "models", "pca.pkl")
CONFIG_PATH  = os.path.join(BASE, "models", "config.pkl")
RESULTS_PATH = os.path.join(BASE, "results_test.txt")
PRED_PATH    = os.path.join(BASE, "predictions_private.csv")


def evaluate(threshold: float | None = None):
    if threshold is None:
        threshold = joblib.load(CONFIG_PATH)["threshold"]
    print(f"Threshold: {threshold}")

    df    = pd.read_csv(PRIVATE_CSV)
    X_raw = np.load(PRIVATE_EMB)
    y     = df["success"].values.astype(int)
    print(f"Private: {X_raw.shape}  positives={y.sum()}/{len(y)}")

    pca   = joblib.load(PCA_PATH)
    model = joblib.load(MODEL_PATH)

    X      = pca.transform(X_raw)
    probs  = model.predict_proba(X)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    # ── Per-row CSV ───────────────────────────────────────────────────────────
    out = pd.DataFrame({
        "founder_uuid":     df["founder_uuid"],
        "label_true":       y,
        "prob_success":     probs.round(6),
        "threshold":        threshold,
        "predict_success":  y_pred,
    })
    out.to_csv(PRED_PATH, index=False)
    print(f"Per-row predictions saved -> {PRED_PATH}")

    # ── Summary metrics ───────────────────────────────────────────────────────
    precision = precision_score(y, y_pred, zero_division=0)
    recall    = recall_score(y, y_pred, zero_division=0)
    f05       = fbeta_score(y, y_pred, beta=0.5, zero_division=0)
    report    = classification_report(y, y_pred, target_names=["failure", "success"])

    lines = [
        "=== Private Test Results ===",
        f"Threshold:  {threshold}",
        f"Precision:  {precision:.4f}",
        f"Recall:     {recall:.4f}",
        f"F0.5:       {f05:.4f}",
        "",
        "Classification Report:",
        report,
    ]
    output = "\n".join(lines)
    print(output)
    with open(RESULTS_PATH, "w") as f:
        f.write(output)
    print(f"Metrics saved -> {RESULTS_PATH}")
    return f05


if __name__ == "__main__":
    evaluate()

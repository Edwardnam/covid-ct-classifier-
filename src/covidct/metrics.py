"""Clinical-style binary metrics. Positive class = COVID (label 1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def safe(a, b):
        return float(a / b) if b else float("nan")

    out = {
        "accuracy": safe(tp + tn, tp + tn + fp + fn),
        "sensitivity": safe(tp, tp + fn),  # recall / true positive rate
        "specificity": safe(tn, tn + fp),  # true negative rate
        "precision": safe(tp, tp + fp),
        "npv": safe(tn, tn + fn),
        "f1": safe(2 * tp, 2 * tp + fp + fn),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "threshold": threshold,
    }
    out["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) == 2 else float("nan")
    return out


def roc_points(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return fpr, tpr, thr

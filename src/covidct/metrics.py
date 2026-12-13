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


def multiclass_metrics(y_true, y_prob, class_names=None) -> dict:
    """y_prob: [N, C] probabilities. Per-class sensitivity/specificity (one-vs-rest), macro ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_cls = y_prob.shape[1]
    names = class_names or [str(i) for i in range(n_cls)]
    y_pred = y_prob.argmax(1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_cls)))
    per_class = {}
    for c, name in enumerate(names):
        tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
        auc = roc_auc_score(y_true == c, y_prob[:, c]) if len(set(y_true == c)) == 2 else float("nan")
        per_class[name] = {
            "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
            "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
            "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
            "roc_auc": float(auc), "n": int(cm[c].sum()),
        }
    aucs = [v["roc_auc"] for v in per_class.values() if not np.isnan(v["roc_auc"])]
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "macro_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_sensitivity": float(np.nanmean([v["sensitivity"] for v in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": names,
    }


def aggregate_by_patient(y_true, y_prob, patients):
    """Average slice probabilities per patient; label = the patient's (single) label."""
    import pandas as pd

    y_prob = np.asarray(y_prob, dtype=float)
    cols = [f"p{i}" for i in range(y_prob.shape[1])] if y_prob.ndim == 2 else ["p"]
    df = pd.DataFrame(y_prob.reshape(len(y_prob), -1), columns=cols)
    df["y"], df["patient"] = np.asarray(y_true), np.asarray(patients)
    g = df.groupby("patient").agg({**{c: "mean" for c in cols}, "y": "first"})
    probs = g[cols].to_numpy()
    return g["y"].to_numpy(), (probs if y_prob.ndim == 2 else probs[:, 0])

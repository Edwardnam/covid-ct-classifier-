"""Pick a decision threshold on the VALIDATION split, then report TEST metrics at that threshold.

    python -m covidct.threshold --checkpoint outputs/<run>/best.pt --target-sensitivity 0.95

The threshold is chosen without looking at the test set, so the test numbers stay an honest estimate.
Writes threshold.json (used by the Gradio demo) and threshold_report.json next to the checkpoint,
plus roc_thresholds_test.png showing the default and tuned operating points.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import build_loaders
from .metrics import binary_metrics, roc_points
from .utils import get_device

KEYS = ["accuracy", "sensitivity", "specificity", "precision", "f1"]


def threshold_for_sensitivity(y_true, y_prob, target: float) -> float:
    """Highest threshold whose sensitivity on (y_true, y_prob) is >= target.

    The highest such threshold gives the best specificity while still meeting the sensitivity goal.
    """
    y_true = np.asarray(y_true).astype(int)
    pos = np.sort(np.asarray(y_prob)[y_true == 1])[::-1]  # COVID scores, high to low
    if len(pos) == 0:
        raise ValueError("No positive samples to tune on")
    k = int(np.ceil(target * len(pos)))  # need at least k positives at or above the threshold
    return float(pos[max(k, 1) - 1])


def threshold_youden(y_true, y_prob) -> float:
    """Threshold maximising sensitivity + specificity - 1 (a balanced alternative)."""
    fpr, tpr, thr = roc_points(y_true, y_prob)
    i = int(np.argmax(tpr - fpr))
    return float(min(thr[i], 1.0))


def bootstrap_ci(y_true, y_prob, threshold: float, n: int = 1000, seed: int = 0) -> dict:
    """95% percentile bootstrap intervals for the main metrics at a fixed threshold."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    samples = {k: [] for k in KEYS + ["roc_auc"]}
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(set(y_true[idx])) < 2:
            continue
        m = binary_metrics(y_true[idx], y_prob[idx], threshold)
        for k in samples:
            samples[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in samples.items()}


def plot_operating_points(y, p, points: dict, out: Path):
    fpr, tpr, _ = roc_points(y, p)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(fpr, tpr, label="ROC (test)")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    for name, m in points.items():
        ax.scatter(1 - m["specificity"], m["sensitivity"], s=60, zorder=3,
                   label=f"{name} (t={m['threshold']:.3g})")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Operating points on test")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    from .evaluate import load_checkpoint
    from .train import predict

    plt.switch_backend("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    device = get_device()
    model, cfg = load_checkpoint(args.checkpoint, device)
    d = cfg["data"]
    loaders = build_loaders(d["splits_csv"], d["image_size"], d["batch_size"], d["num_workers"])
    y_val, p_val = predict(model, loaders["val"], device)
    y_test, p_test = predict(model, loaders["test"], device)

    thresholds = {
        "default": 0.5,
        f"sens>={args.target_sensitivity:.2f}": threshold_for_sensitivity(y_val, p_val, args.target_sensitivity),
        "youden": threshold_youden(y_val, p_val),
    }
    report = {}
    for name, t in thresholds.items():
        report[name] = {
            "threshold": t,
            "val": binary_metrics(y_val, p_val, t),
            "test": binary_metrics(y_test, p_test, t),
            "test_ci95": bootstrap_ci(y_test, p_test, t, args.bootstrap),
        }

    out_dir = Path(args.checkpoint).parent
    chosen = f"sens>={args.target_sensitivity:.2f}"
    (out_dir / "threshold.json").write_text(json.dumps(
        {"threshold": thresholds[chosen], "rule": chosen, "chosen_on": "val"}, indent=2))
    (out_dir / "threshold_report.json").write_text(json.dumps(report, indent=2))
    plot_operating_points(y_test, p_test, {k: v["test"] for k, v in report.items()},
                          out_dir / "roc_thresholds_test.png")

    print(f"{'rule':<12} {'thr':>6} | " + " ".join(f"{k:>11}" for k in KEYS) + "   (TEST, 95% CI)")
    for name, r in report.items():
        cells = [f"{r['test'][k]:.3f}" for k in KEYS]
        print(f"{name:<12} {r['threshold']:>9.3g} | " + " ".join(f"{c:>11}" for c in cells))
        print(" " * 22 + " ".join(f"{'[%.2f-%.2f]' % tuple(r['test_ci95'][k]):>11}" for k in KEYS))
    print(f"\nTest ROC-AUC {report['default']['test']['roc_auc']:.3f} "
          f"[{report['default']['test_ci95']['roc_auc'][0]:.3f}-{report['default']['test_ci95']['roc_auc'][1]:.3f}]")
    print(f"Saved {out_dir / 'threshold.json'} (demo uses this) and threshold_report.json")


if __name__ == "__main__":
    main()

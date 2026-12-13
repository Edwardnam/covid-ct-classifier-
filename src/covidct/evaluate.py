"""Evaluate a checkpoint on the test split: confusion matrix, sensitivity, specificity, ROC-AUC.

    python -m covidct.evaluate --checkpoint outputs/<run>/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import CLASSES
from .data import build_loaders
from .metrics import aggregate_by_patient, binary_metrics, multiclass_metrics, roc_points
from .models import build_model
from .train import predict
from .utils import get_device


def load_checkpoint(path: str | Path, device=None):
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = ckpt["config"]["model"]
    model = build_model(ckpt["model_name"], pretrained=False, dropout=m.get("dropout", 0.3),
                        num_classes=m.get("num_classes", 2))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["config"]


def plot_confusion(metrics: dict, out: Path):
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion_multi(cm, names, title: str, out: Path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_roc(y, p, auc: float, out: Path):
    fpr, tpr, _ = roc_points(y, p)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curve (test)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    # Headless backend only for the CLI; importing this module (e.g. in a notebook) keeps inline plots working.
    plt.switch_backend("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", help="val, test, or e.g. external")
    ap.add_argument("--splits-csv", default=None, help="Evaluate on another dataset's splits CSV")
    ap.add_argument("--tag", default=None, help="Suffix for output files, e.g. covidxct")
    ap.add_argument("--threshold", default="0.5", help="A number, or 'tuned' to use threshold.json")
    args = ap.parse_args()

    device = get_device()
    model, cfg = load_checkpoint(args.checkpoint, device)
    d = cfg["data"]
    out_dir = Path(args.checkpoint).parent
    if args.threshold == "tuned":
        threshold = json.loads((out_dir / "threshold.json").read_text())["threshold"]
    else:
        threshold = float(args.threshold)
    csv = args.splits_csv or d["splits_csv"]
    loader = build_loaders(csv, d["image_size"], d["batch_size"], d["num_workers"], splits=(args.split,))[args.split]
    y, p = predict(model, loader, device)
    name = f"{args.split}_{args.tag}" if args.tag else args.split

    if p.ndim == 2:  # multi-class
        names = d.get("class_names")
        metrics = {"slice": multiclass_metrics(y, p, names)}
        plot_confusion_multi(metrics["slice"]["confusion_matrix"], metrics["slice"]["class_names"],
                             f"Confusion matrix ({name}, slices)", out_dir / f"confusion_{name}.png")
        patients = pd.read_csv(csv).query("split == @args.split")
        if "patient" in patients.columns:
            yp, pp = aggregate_by_patient(y, p, patients["patient"].to_numpy())
            metrics["patient"] = multiclass_metrics(yp, pp, names)
            plot_confusion_multi(metrics["patient"]["confusion_matrix"], metrics["patient"]["class_names"],
                                 f"Confusion matrix ({name}, patients)", out_dir / f"confusion_{name}_patient.png")
        (out_dir / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2))
        for level, m in metrics.items():
            print(f"\n[{level}-level] accuracy {m['accuracy']:.3f}  macro ROC-AUC {m['macro_roc_auc']:.3f}")
            for cls, v in m["per_class"].items():
                print(f"  {cls:<10} n={v['n']:<5} sens {v['sensitivity']:.3f}  spec {v['specificity']:.3f}  auc {v['roc_auc']:.3f}")
        return

    metrics = binary_metrics(y, p, threshold)
    metrics["n"] = int(len(y))
    metrics["splits_csv"] = str(csv)
    (out_dir / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(metrics, out_dir / f"confusion_{name}.png")
    plot_roc(y, p, metrics["roc_auc"], out_dir / f"roc_{name}.png")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

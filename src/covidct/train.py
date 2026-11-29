"""Train a classifier.

    python -m covidct.train --config configs/default.yaml
    python -m covidct.train --config configs/simple_cnn.yaml train.epochs=5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .data import build_loaders, class_weights
from .metrics import binary_metrics
from .models import build_model
from .utils import get_device, load_config, seed_everything


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def train(cfg: dict) -> Path:
    seed_everything(cfg["seed"])
    device = get_device()
    run_dir = Path(cfg["output_dir"]) / f"{cfg['model']['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    d = cfg["data"]
    loaders = build_loaders(d["splits_csv"], d["image_size"], d["batch_size"], d["num_workers"])
    m = cfg["model"]
    model = build_model(m["name"], m["pretrained"], m["freeze_backbone"], m["dropout"]).to(device)

    t = cfg["train"]
    criterion = nn.CrossEntropyLoss(weight=class_weights(d["splits_csv"]).to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"])
    use_amp = t.get("amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc, patience, history = -1.0, 0, []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
        scheduler.step()

        train_loss = running / len(loaders["train"].dataset)
        y_val, p_val = predict(model, loaders["val"], device)
        val = binary_metrics(y_val, p_val)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})
        print(
            f"epoch {epoch:3d} | loss {train_loss:.4f} | val auc {val['roc_auc']:.4f} "
            f"sens {val['sensitivity']:.3f} spec {val['specificity']:.3f}"
        )

        score = val["roc_auc"] if not np.isnan(val["roc_auc"]) else val["accuracy"]
        if score > best_auc:
            best_auc, patience = score, 0
            torch.save({"model_name": m["name"], "state_dict": model.state_dict(), "config": cfg}, run_dir / "best.pt")
        else:
            patience += 1
            if patience >= t["early_stopping_patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best val score {best_auc:.4f}. Checkpoint: {run_dir / 'best.pt'}")
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    args = ap.parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()

"""Minimal Grad-CAM (Selvaraju et al., 2017) with no extra dependencies.

    python -m covidct.gradcam --checkpoint outputs/<run>/best.pt --image path/to/slice.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import CLASSES
from .data import build_transforms
from .models import gradcam_target_layer


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _m, _i, out):
        self.activations = out.detach()

    def _save_grad(self, _m, _gi, go):
        self.gradients = go[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """Returns (heatmap HxW in [0,1], predicted class, class probabilities)."""
        x = x.requires_grad_(True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].detach()
        if class_idx is None:
            class_idx = int(probs.argmax())
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), class_idx, probs.cpu().numpy()


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    import matplotlib.cm as cm

    base = image.convert("RGB").resize(cam.shape[::-1])
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    return Image.blend(base, Image.fromarray(heat), alpha)


def explain(model, model_name: str, image: Image.Image, image_size: int = 224, device="cpu",
            class_idx: int | None = None):
    """Grad-CAM overlay. class_idx=None explains the predicted class; class_idx=1 always shows
    evidence FOR COVID, which makes maps comparable across images."""
    tf = build_transforms(image_size, train=False)
    x = tf(image.convert("L")).unsqueeze(0).to(device)
    cam, pred, probs = GradCAM(model, gradcam_target_layer(model, model_name))(x, class_idx)
    pred = int(probs.argmax())
    return overlay(image, cam), pred, probs


def main():
    from .evaluate import load_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, cfg = load_checkpoint(args.checkpoint, "cpu")
    img = Image.open(args.image)
    vis, pred, probs = explain(model, cfg["model"]["name"], img, cfg["data"]["image_size"])
    out = Path(args.out or Path(args.checkpoint).parent / f"gradcam_{Path(args.image).stem}.png")
    vis.save(out)
    print(f"Predicted {CLASSES[pred]} (p_COVID={probs[1]:.3f}). Saved {out}")


if __name__ == "__main__":
    main()

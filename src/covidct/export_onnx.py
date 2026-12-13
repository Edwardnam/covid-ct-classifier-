"""Export a trained checkpoint to ONNX for the in-browser demo (web/index.html).

    python -m covidct.export_onnx --checkpoint outputs/<run>/best.pt --out web/model.onnx

The exported graph takes a normalised image tensor [1, 3, 224, 224] and returns:
  probs [1, 2]  softmax probabilities (index 1 = COVID)
  cam   [1, H, W]  class activation map for COVID at the last conv layer (e.g. 7x7), ReLU'd, unnormalised

For a "global average pool -> linear" head, Grad-CAM's channel weights are exactly the linear layer's
weights (divided by H*W), so this forward-only CAM matches Grad-CAM up to scale and needs no gradients.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .evaluate import load_checkpoint


class CamWrapper(nn.Module):
    def __init__(self, model: nn.Module, name: str):
        super().__init__()
        name = name.lower()
        if name == "efficientnet_b0":
            self.body = model.features
            linear = model.classifier[-1]
        elif name == "resnet50":
            self.body = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                                      model.layer1, model.layer2, model.layer3, model.layer4)
            linear = model.fc[-1]
        else:
            raise ValueError(f"Export supports efficientnet_b0 and resnet50, not {name}")
        self.linear = linear

    def forward(self, x):
        fmap = self.body(x)                       # [1, C, H, W]
        logits = self.linear(fmap.mean(dim=(2, 3)))
        probs = torch.softmax(logits, dim=1)
        w = self.linear.weight[-1].view(1, -1, 1, 1)  # COVID = last class (1 of 2, or 2 of 3)
        cam = torch.relu((w * fmap).sum(dim=1))   # [1, H, W]
        return probs, cam


def export(checkpoint: str, out: str, image_size: int = 224) -> Path:
    model, cfg = load_checkpoint(checkpoint, "cpu")
    wrapper = CamWrapper(model, cfg["model"]["name"]).eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, (dummy,), str(out), input_names=["input"], output_names=["probs", "cam"],
                      opset_version=17, dynamo=False)

    # Check the ONNX graph against PyTorch.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    p_onnx, c_onnx = sess.run(None, {"input": dummy.numpy()})
    with torch.no_grad():
        p_t, c_t = wrapper(dummy)
    assert np.allclose(p_onnx, p_t.numpy(), atol=1e-4), "ONNX probabilities differ from PyTorch"
    assert np.allclose(c_onnx, c_t.numpy(), atol=1e-3 * max(1.0, float(c_t.abs().max()))), "ONNX CAM differs"

    # Ship the tuned threshold next to the model if it exists.
    thr = Path(checkpoint).parent / "threshold.json"
    if thr.exists():
        shutil.copy(thr, out.parent / "threshold.json")
    else:
        (out.parent / "threshold.json").write_text(json.dumps({"threshold": 0.5, "rule": "default"}))
    print(f"Exported {out} ({out.stat().st_size / 1e6:.1f} MB); outputs match PyTorch. "
          f"Wrote {out.parent / 'threshold.json'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="web/model.onnx")
    args = ap.parse_args()
    export(args.checkpoint, args.out)


if __name__ == "__main__":
    main()

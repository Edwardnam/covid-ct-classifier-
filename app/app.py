"""Gradio demo with Grad-CAM. Runs locally or as a Hugging Face Space.

Local:   python app/app.py --checkpoint outputs/<run>/best.pt
Space:   copy app/, src/covidct/ and a checkpoint (as model.pt) into the Space repo; see app/README.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for Spaces, where covidct/ sits beside app.py

from covidct import CLASSES  # noqa: E402
from covidct.evaluate import load_checkpoint  # noqa: E402
from covidct.gradcam import explain  # noqa: E402

DISCLAIMER = (
    "**Research demo only. Not a medical device and not for diagnosis.** "
    "Trained on a small public dataset; results do not generalise to real clinical use."
)


def build_demo(checkpoint: str):
    model, cfg = load_checkpoint(checkpoint, "cpu")
    name, size = cfg["model"]["name"], cfg["data"]["image_size"]
    # Tuned threshold from `python -m covidct.threshold`, stored next to the checkpoint.
    thr_file = Path(checkpoint).parent / "threshold.json"
    threshold = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else 0.5

    def predict(image):
        if image is None:
            return None, None, ""
        vis, _, probs = explain(model, name, image, size, class_idx=1)
        call = "COVID-19 suspected" if probs[1] >= threshold else "No COVID-19 pattern detected"
        decision = f"**Model output:** {call} (p(COVID) = {probs[1]:.3g}, decision threshold = {threshold:.3g})"
        return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}, vis, decision

    with gr.Blocks(title="COVID-19 CT classifier") as demo:
        gr.Markdown("# COVID-19 vs non-COVID chest CT classifier\n" + DISCLAIMER)
        with gr.Row():
            inp = gr.Image(type="pil", label="CT slice")
            with gr.Column():
                label = gr.Label(num_top_classes=2, label="Probabilities")
                decision = gr.Markdown()
                cam = gr.Image(type="pil", label="Grad-CAM: regions supporting a COVID prediction")
        gr.Button("Classify").click(predict, inputs=inp, outputs=[label, cam, decision])
        examples = sorted((Path(__file__).parent / "examples").glob("*.png"))
        if examples:
            gr.Examples([[str(e)] for e in examples], inputs=inp)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    default = os.environ.get("MODEL_PATH") or next(
        (str(here / n) for n in ("model.pt", "best.pt") if (here / n).exists()), "model.pt")
    ap.add_argument("--checkpoint", default=default)
    args = ap.parse_args()
    build_demo(args.checkpoint).launch()

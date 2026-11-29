"""Gradio demo with Grad-CAM. Runs locally or as a Hugging Face Space.

Local:   python app/app.py --checkpoint outputs/<run>/best.pt
Space:   copy app/, src/covidct/ and a checkpoint (as model.pt) into the Space repo; see app/README.md.
"""
from __future__ import annotations

import argparse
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

    def predict(image):
        if image is None:
            return None, None
        vis, _, probs = explain(model, name, image, size)
        return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}, vis

    with gr.Blocks(title="COVID-19 CT classifier") as demo:
        gr.Markdown("# COVID-19 vs non-COVID chest CT classifier\n" + DISCLAIMER)
        with gr.Row():
            inp = gr.Image(type="pil", label="CT slice")
            with gr.Column():
                label = gr.Label(num_top_classes=2, label="Prediction")
                cam = gr.Image(type="pil", label="Grad-CAM (where the model looked)")
        gr.Button("Classify").click(predict, inputs=inp, outputs=[label, cam])
        examples = sorted((Path(__file__).parent / "examples").glob("*.png"))
        if examples:
            gr.Examples([[str(e)] for e in examples], inputs=inp)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("MODEL_PATH", "model.pt"))
    args = ap.parse_args()
    build_demo(args.checkpoint).launch()

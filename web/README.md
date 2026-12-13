# In-browser demo (free Hugging Face Static Space)

The model runs client-side with [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/), so the demo
needs no server and uploaded images never leave the visitor's device.

1. Export the trained model (writes `web/model.onnx` and `web/threshold.json`):
   ```bash
   python -m covidct.export_onnx --checkpoint outputs/<run>/best.pt --out web/model.onnx
   ```
   The export adds a class-activation map output. For a global-average-pool + linear head this equals
   Grad-CAM up to scale, so the browser needs no gradients.
2. Preview locally: `cd web && python -m http.server 8000`, then open http://localhost:8000
3. Create a Space at https://huggingface.co/new-space with SDK **Static** (free), then upload:
   `index.html`, `model.onnx`, `threshold.json`, and `SPACE_README.md` renamed to `README.md`.

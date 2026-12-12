# Deploying the demo to Hugging Face Spaces

1. Create a new Space (SDK: **Gradio**, hardware: CPU basic is fine).
2. Copy into the Space repo:
   - `app/app.py` → `app.py`
   - `app/requirements.txt` → `requirements.txt`
   - `src/covidct/` → `covidct/`
   - your trained checkpoint → `model.pt` (track it with Git LFS: `git lfs track "*.pt"`)
   - `threshold.json` from the same run folder (written by `python -m covidct.threshold`), so the demo uses the tuned cutoff
   - optional: a few **de-identified, public-dataset** example slices into `examples/`
3. Add this front-matter at the top of the Space's `README.md`:

```yaml
---
title: COVID-19 CT Classifier
emoji: 🫁
sdk: gradio
app_file: app.py
pinned: false
---
```

Keep the "not a diagnostic tool" disclaimer visible in the UI.

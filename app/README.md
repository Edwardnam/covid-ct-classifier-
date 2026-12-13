# Deploying the demo to Hugging Face Spaces

1. Create a new Space at https://huggingface.co/new-space (SDK: **Gradio**, hardware: **CPU basic**, free).
2. Upload these files to the Space (Files tab → Add file → Upload files):
   - `app/app.py` → `app.py`
   - `app/requirements.txt` → `requirements.txt` (Gradio itself is provided by the Space SDK)
   - `app/SPACE_README.md` → `README.md` (replaces the Space's default README; holds the Space config)
   - `src/covidct/` → `covidct/` (the whole folder)
   - your trained checkpoint `best.pt` (or `model.pt`) and its `threshold.json` from the same run folder
3. The Space builds automatically (a few minutes). Check the **Logs** tab if it fails.

`app.py` loads `model.pt` or `best.pt` from its own folder (or `MODEL_PATH`), and reads `threshold.json`
beside it for the tuned decision threshold. Keep the "not a diagnostic tool" disclaimer visible.

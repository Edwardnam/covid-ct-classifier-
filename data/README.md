# Data

Datasets are **not** committed to this repo. Download them here with:

```bash
bash scripts/download_data.sh
```

Expected layout after download (SARS-CoV-2 CT-scan dataset, Kaggle `plameneduardo/sarscov2-ctscan-dataset`):

```
data/raw/sarscov2/
├── COVID/        # ~1,252 slices from COVID-19 positive patients
└── non-COVID/    # ~1,230 slices from non-COVID patients
```

Then build the split file:

```bash
python scripts/make_splits.py --data-dir data/raw/sarscov2 --out data/splits.csv
```

## About patient-level splitting

Many CT slices come from the same patient. If slices from one patient land in both train and test,
the model can "recognise the patient" instead of the disease, and test scores look far better than
they really are (data leakage).

The Kaggle release of this dataset **does not ship patient IDs**. `make_splits.py` therefore supports:

1. `--metadata path.csv` with columns `filename,patient_id` (use this if you obtain or build a mapping).
2. A fallback that groups images by a filename-derived key and prints a loud warning that the split
   may not be truly patient-level.

COVIDx-CT does include patient IDs, which is one reason it is on the roadmap.

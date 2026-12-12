# COVID-19 vs non-COVID Chest CT Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Edwardnam/covid-ct-classifier-/blob/main/notebooks/colab_quickstart.ipynb)

Binary classification of chest CT slices (COVID-19 vs non-COVID) with PyTorch: a small CNN baseline,
transfer learning with ResNet50 and EfficientNet-B0, clinical-style evaluation, Grad-CAM explanations
and a Gradio demo for Hugging Face Spaces.

> ⚠️ **Not a diagnostic tool.** This is a learning and portfolio project trained on a small public
> dataset. It has not been clinically validated and must not be used to make medical decisions.

## Goals

- Build a clean, reproducible end-to-end medical imaging pipeline.
- Compare a from-scratch CNN against ImageNet transfer learning.
- Report metrics that matter clinically (sensitivity, specificity, ROC-AUC), not only accuracy.
- Make predictions inspectable with Grad-CAM.
- Ship an interactive demo.

## Dataset

[SARS-CoV-2 CT-scan dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset)
(Soares et al., 2020): ~2,482 CT slices, ~1,252 COVID-19 positive and ~1,230 non-COVID, collected
from hospitals in São Paulo, Brazil. [COVIDx-CT](https://github.com/haydengunraj/COVIDNet-CT) is on the
roadmap as a larger, patient-labelled alternative.

Datasets are never committed. See [`data/README.md`](data/README.md) for download and layout, and for
why patient-level splitting matters.

## Project structure

```
├── app/                    Gradio demo (+ Hugging Face Spaces notes)
├── configs/                YAML configs: simple_cnn, resnet50 (default), efficientnet_b0
├── data/                   Downloaded data lives here (git-ignored)
├── notebooks/              Colab quickstart
├── scripts/
│   ├── download_data.sh    Kaggle download
│   └── make_splits.py      Grouped train/val/test split → data/splits.csv
├── src/covidct/
│   ├── data.py             Indexing, patient-level split, transforms, DataLoaders
│   ├── models.py           SimpleCNN, ResNet50, EfficientNet-B0
│   ├── train.py            Training loop (AdamW, cosine LR, AMP, early stopping)
│   ├── evaluate.py         Confusion matrix, sensitivity, specificity, ROC-AUC, plots
│   ├── metrics.py          Metric helpers
│   └── gradcam.py          Dependency-free Grad-CAM
└── tests/                  Smoke tests on synthetic images
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# 1. Data (needs ~/.kaggle/kaggle.json)
bash scripts/download_data.sh
python scripts/make_splits.py --data-dir data/raw/sarscov2 --out data/splits.csv

# 2. Train (override any config key on the command line)
python -m covidct.train --config configs/simple_cnn.yaml
python -m covidct.train --config configs/default.yaml            # ResNet50
python -m covidct.train --config configs/efficientnet_b0.yaml train.epochs=20

# 3. Evaluate on the held-out test split
python -m covidct.evaluate --checkpoint outputs/<run>/best.pt

# 4. Explain a prediction
python -m covidct.gradcam --checkpoint outputs/<run>/best.pt --image path/to/slice.png

# 5. Demo
python app/app.py --checkpoint outputs/<run>/best.pt

# Tests
pytest -q
```

No GPU? Use the [Colab notebook](notebooks/colab_quickstart.ipynb).

## Method

- **Split:** 70 / 15 / 15 train / val / test using `GroupShuffleSplit`, grouped by patient so no patient
  appears in two splits (see limitations).
- **Preprocessing:** grayscale → 3 channels, resize to 224×224, ImageNet normalisation.
- **Augmentation (train only, kept light):** random resized crop (85–100%), horizontal flip,
  ±10° rotation, small brightness/contrast jitter.
- **Models:** 4-block CNN baseline (~0.4M params); ResNet50 and EfficientNet-B0 fine-tuned from ImageNet.
- **Training:** class-weighted cross-entropy, AdamW, cosine LR schedule, mixed precision on CUDA,
  early stopping on validation ROC-AUC.

## Results

Test split (373 slices: 197 COVID, 176 non-COVID), decision threshold 0.5. Image-level split, see
[Limitations](#limitations): numbers are likely optimistic.

| Model           | Accuracy | Sensitivity | Specificity | ROC-AUC |
|-----------------|---------:|------------:|------------:|--------:|
| SimpleCNN       |    0.826 |       0.716 |       0.949 |   0.935 |
| ResNet50        |    0.912 |       0.832 |       1.000 |   0.996 |
| EfficientNet-B0 |    0.914 |       0.838 |       1.000 |   0.996 |

**Takeaways**

- Transfer learning clearly beats the from-scratch baseline: ROC-AUC 0.996 vs 0.935, and ~70% fewer
  missed COVID slices (32 vs 56).
- ResNet50 and EfficientNet-B0 are effectively tied; EfficientNet-B0 was selected as the final model on
  validation AUC (0.9928 vs 0.9912) and is ~5x smaller (5.3M vs 25.6M parameters).
- At the default 0.5 threshold the models are conservative: zero false positives, but ~16% of COVID
  slices are missed. The near-perfect AUC means a lower threshold, tuned on validation, should raise
  sensitivity at little cost to specificity (see roadmap).

<!-- TODO: add confusion matrix, ROC curve and Grad-CAM examples, e.g. docs/img/roc_efficientnet_b0.png -->

## Roadmap

- [x] Project scaffold, data pipeline, models, evaluation, Grad-CAM, demo
- [x] Train all three models and fill in the results table
- [ ] Threshold tuning on validation (e.g. fix sensitivity ≥ 0.95, report specificity)
- [ ] Calibration (reliability diagram, temperature scaling)
- [ ] Bootstrap confidence intervals for test metrics
- [ ] Add COVIDx-CT with true patient-level splits; cross-dataset evaluation
- [ ] Deploy the Gradio demo to Hugging Face Spaces
- [ ] Experiment tracking (Weights & Biases or MLflow)

## Limitations

- **Small, single-region dataset.** ~2.5k slices from a limited number of patients in one hospital
  network. Models are unlikely to generalise to other scanners, protocols or populations.
- **No patient IDs in the Kaggle release.** True patient-level splitting needs a filename → patient
  mapping. Without it, slices from one patient can appear in both train and test, inflating metrics.
  The split script warns when this happens.
- **Slice-level, not study-level.** Real diagnosis uses full CT volumes plus clinical context.
- **Shortcut learning risk.** High scores may come from image artefacts (borders, text, contrast)
  rather than lung pathology. Grad-CAM helps spot this but does not rule it out.
- **"Non-COVID" is heterogeneous.** It mixes healthy scans and other lung diseases.

## Disclaimer

This software is for educational and research purposes only. It is not a medical device, has not been
reviewed by any regulatory body, and must not be used for diagnosis, treatment or any clinical decision.

## References

- Soares, E., Angelov, P., Biaso, S., Froes, M. H., & Abe, D. K. (2020). *SARS-CoV-2 CT-scan dataset:
  A large dataset of real patients CT scans for SARS-CoV-2 identification.* medRxiv.
- Gunraj, H., Wang, L., & Wong, A. (2020). *COVIDNet-CT.* Frontiers in Medicine.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization.* ICCV.

# COVID-19 vs non-COVID Chest CT Classifier

[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face-blue)](https://huggingface.co/spaces/EdwardNam/covid-ct-classifier)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Edwardnam/covid-ct-classifier-/blob/main/notebooks/colab_quickstart.ipynb)

**▶ [Try the live demo](https://huggingface.co/spaces/EdwardNam/covid-ct-classifier):** upload a chest CT slice and get a prediction and heatmap. The model runs entirely in your browser (ONNX + onnxruntime-web), so images never leave your device.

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
├── app/                    Gradio demo (local / paid Spaces)
├── web/                    Free in-browser demo (ONNX + onnxruntime-web, Static Space)
├── configs/                YAML configs: simple_cnn, resnet50 (default), efficientnet_b0, covidxct_3class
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
│   ├── threshold.py        Validation-based threshold tuning + bootstrap CIs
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

# 3b. Tune the decision threshold on validation, report test with 95% CIs
python -m covidct.threshold --checkpoint outputs/<run>/best.pt --target-sensitivity 0.95

# 4. Explain a prediction
python -m covidct.gradcam --checkpoint outputs/<run>/best.pt --image path/to/slice.png

# 5. Demo (local Gradio app)
python app/app.py --checkpoint outputs/<run>/best.pt

# 6. Free in-browser demo: export to ONNX, then see web/README.md
python -m covidct.export_onnx --checkpoint outputs/<run>/best.pt --out web/model.onnx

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

### Tuned decision threshold (EfficientNet-B0)

The default 0.5 cutoff misses COVID slices, which is the costlier error for screening. The threshold was
chosen on the **validation** split as the highest cutoff reaching ≥95% sensitivity, then applied once to
the test split. Brackets are 95% bootstrap confidence intervals (1,000 resamples).

| Threshold (chosen on val)    | Accuracy           | Sensitivity        | Specificity        | Precision          |
|------------------------------|--------------------|--------------------|--------------------|--------------------|
| Default, t = 0.5             | 0.914 [0.88–0.94]  | 0.838 [0.78–0.88]  | 1.000 [1.00–1.00]  | 1.000 [1.00–1.00]  |
| **Sensitivity ≥ 0.95, t = 0.003** | **0.968 [0.95–0.98]** | **0.980 [0.96–1.00]** | **0.955 [0.92–0.98]** | **0.960 [0.93–0.99]** |
| Youden, t = 0.001            | 0.954 [0.93–0.98]  | 0.980 [0.96–1.00]  | 0.926 [0.89–0.96]  | 0.937 [0.90–0.97]  |

Test ROC-AUC 0.996 [0.992–0.999].

- Missed COVID slices fall from **32 to 4** (of 197), at the cost of **8 false positives** (of 176).
- The tuned threshold is tiny (0.003): the model pushes probabilities to the extremes, so its scores rank
  well but are **not calibrated**. A threshold this small is fragile under distribution shift; calibration
  (e.g. temperature scaling) is on the roadmap.

<!-- TODO: add docs/img/roc_thresholds_test.png (rerun covidct.threshold after git pull for exact t labels) -->

**Takeaways**

- Transfer learning clearly beats the from-scratch baseline: ROC-AUC 0.996 vs 0.935, and ~70% fewer
  missed COVID slices (32 vs 56).
- ResNet50 and EfficientNet-B0 are effectively tied; EfficientNet-B0 was selected as the final model on
  validation AUC (0.9928 vs 0.9912) and is ~5x smaller (5.3M vs 25.6M parameters).
- At the default 0.5 threshold the models are conservative: zero false positives, but ~16% of COVID
  slices are missed. The near-perfect AUC means a lower threshold, tuned on validation, should raise
  sensitivity at little cost to specificity (see roadmap).

## External validation (COVIDx-CT)

The EfficientNet-B0 above was trained only on the Kaggle SARS-CoV-2 dataset (Brazil). To check whether it
learned COVID-19 or dataset-specific cues, it was tested, **without retraining**, on scans from hospitals it
never saw (COVIDx-CT, body-cropped slices, patient-disjoint sampling; see `notebooks/step2_covidxct.ipynb`).

| External test set                 | Slices | Threshold       | ROC-AUC | Sensitivity | Specificity |
|-----------------------------------|-------:|-----------------|--------:|------------:|------------:|
| CNCB, China (COVID-19 vs Normal)  |  2,177 | 0.5             |   0.983 |       0.903 |       0.960 |
| CNCB, China (COVID-19 vs Normal)  |  2,177 | tuned (0.003)   |   0.983 |       1.000 |       0.520 |
| COVID-CT-MD, Iran (COVID-19 only) |    890 | 0.5             |       – |       0.191 |           – |
| COVID-CT-MD, Iran (COVID-19 only) |    890 | tuned (0.003)   |       – |       0.609 |           – |

**What this shows**

- **Generalisation depends heavily on the target hospital.** On CNCB the model still ranks COVID-19 vs Normal
  well (AUC 0.983), but on COVID-CT-MD it misses most COVID-19 slices (sensitivity 0.19 at 0.5).
- **The tuned threshold does not transfer.** It fixes sensitivity but halves specificity on CNCB (0.96 → 0.52):
  a threshold tuned on one hospital's score distribution is unreliable elsewhere, as the calibration caveat predicted.
- The in-distribution 0.996 AUC therefore overstates real-world performance. COVID-CT-MD Normal/Pneumonia cases
  are being added so its AUC can be measured. *(TODO)*

## Explainability (Grad-CAM)

Grad-CAM heatmaps for EfficientNet-B0 on 8 random test slices (top: true COVID, bottom: true non-COVID).
Each map highlights the evidence for the class the model *predicted*: red = strong influence, blue = little.

![Grad-CAM on test slices](docs/img/gradcam_grid.png)

**What the heatmaps show**

- **Correct COVID predictions focus on plausible lesions.** In the two detected cases (p = 0.66 and 1.00),
  attention concentrates on a focal region of the posterior lower lobe, where COVID-19 ground-glass
  opacities typically appear.
- **Missed COVID slices are confidently wrong.** Two COVID slices scored p ≤ 0.02, with attention on the
  chest wall and image borders. Labels are assigned per patient, so some COVID-labelled slices may contain
  no visible lesion; the confident errors also point to poor calibration.
- **Non-COVID predictions rely largely on regions outside the lungs** (body outline, chest wall, spine,
  image edges). Combined with visible differences in contrast and framing between the two classes, this
  suggests the model has partly learned dataset-specific acquisition characteristics rather than disease
  alone.

**Takeaway:** when the model detects COVID it looks in the right place, but its near-perfect ROC-AUC is
likely inflated by shortcut features and is unlikely to transfer to scans from other hospitals or scanners.
Validating on an external dataset (e.g. COVIDx-CT) is the most important next step.

<!-- TODO: optionally add confusion matrix and ROC curve images, e.g. docs/img/roc_efficientnet_b0.png -->

## Roadmap

- [x] Project scaffold, data pipeline, models, evaluation, Grad-CAM, demo
- [x] Grad-CAM analysis of the final model
- [x] Train all three models and fill in the results table
- [x] Threshold tuning on validation (sensitivity ≥ 0.95 → test sensitivity 0.98, specificity 0.955)
- [ ] Calibration (reliability diagram, temperature scaling)
- [x] Bootstrap confidence intervals for test metrics
- [ ] Add COVIDx-CT with true patient-level splits; cross-dataset evaluation (tests the shortcut concern)
- [ ] Lung segmentation / masking so the model can only use lung tissue
- [x] Deploy the in-browser demo to a free Hugging Face Static Space
- [ ] Experiment tracking (Weights & Biases or MLflow)

## Limitations

- **Small, single-region dataset.** ~2.5k slices from a limited number of patients in one hospital
  network. Models are unlikely to generalise to other scanners, protocols or populations.
- **No patient IDs in the Kaggle release.** True patient-level splitting needs a filename → patient
  mapping. Without it, slices from one patient can appear in both train and test, inflating metrics.
  The split script warns when this happens.
- **Slice-level, not study-level.** Real diagnosis uses full CT volumes plus clinical context.
- **Shortcut learning (observed).** Grad-CAM shows non-COVID predictions relying largely on regions
  outside the lungs, so high scores partly reflect image characteristics (framing, contrast, scanner)
  rather than lung pathology. See [Explainability](#explainability-grad-cam).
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

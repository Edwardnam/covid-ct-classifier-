---
title: COVID-19 CT Classifier
emoji: 🫁
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: COVID-19 vs non-COVID chest CT slices, with Grad-CAM
---

# COVID-19 vs non-COVID chest CT classifier

Upload a chest CT slice to get the model's COVID-19 probability and a Grad-CAM heatmap of the regions
that supported a COVID prediction.

> ⚠️ **Research demo only. Not a medical device and not for diagnosis.**

- **Model:** EfficientNet-B0 fine-tuned from ImageNet, decision threshold tuned on validation for ≥95% sensitivity.
- **Test results:** sensitivity 0.980, specificity 0.955, ROC-AUC 0.996 (image-level split, likely optimistic).
- **Known limitation:** Grad-CAM shows the model partly relies on non-lung image features; it is unlikely to
  generalise to other hospitals' scanners.
- **Data:** [SARS-CoV-2 CT-scan dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset)
  (Soares et al., 2020), CC BY-NC-SA 4.0.
- **Code:** https://github.com/Edwardnam/covid-ct-classifier-

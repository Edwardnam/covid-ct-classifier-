---
title: COVID-19 CT Classifier
emoji: 🫁
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-sa-4.0
short_description: COVID-19 vs non-COVID chest CT, runs in your browser
---

# COVID-19 vs non-COVID chest CT classifier (in-browser)

EfficientNet-B0 exported to ONNX and run with onnxruntime-web: images never leave your device.
Shows p(COVID), a decision at a validation-tuned threshold, and a class-activation heatmap.

> ⚠️ Research demo only. Not a medical device and not for diagnosis.

Code, training and evaluation: https://github.com/Edwardnam/covid-ct-classifier-

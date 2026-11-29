#!/usr/bin/env bash
# Download the SARS-CoV-2 CT-scan dataset from Kaggle.
# Requires a Kaggle API token: https://www.kaggle.com/settings -> "Create New Token",
# then place kaggle.json at ~/.kaggle/kaggle.json (chmod 600).
set -euo pipefail

DEST="${1:-data/raw/sarscov2}"
mkdir -p "$DEST"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "kaggle CLI not found. Install with: pip install kaggle" >&2
  exit 1
fi

kaggle datasets download -d plameneduardo/sarscov2-ctscan-dataset -p "$DEST" --unzip

echo "Downloaded to $DEST"
ls "$DEST"
echo "Next: python scripts/make_splits.py --data-dir $DEST --out data/splits.csv"

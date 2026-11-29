"""Index the dataset and write a grouped train/val/test split CSV.

    python scripts/make_splits.py --data-dir data/raw/sarscov2 --out data/splits.csv
    python scripts/make_splits.py --data-dir data/raw/sarscov2 --metadata data/patients.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from covidct.data import index_images, make_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/sarscov2")
    ap.add_argument("--out", default="data/splits.csv")
    ap.add_argument("--metadata", default=None, help="CSV with filename,patient_id")
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = make_splits(index_images(args.data_dir), args.metadata, args.val_size, args.test_size, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "non-COVID", 1: "COVID"}))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

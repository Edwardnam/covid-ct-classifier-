"""Summarise COVIDx-CT label files before building a training subset.

    python scripts/inspect_covidxct.py --dir data/covidxct

Expects the official split files (lines: "<filename> <class> <xmin> <ymin> <xmax> <ymax>",
class 0=Normal, 1=Pneumonia, 2=COVID-19) and optionally metadata.csv.
Prints counts per split/class, filename patterns (a proxy for data source), and guessed patient counts.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

CLASSES = {0: "Normal", 1: "Pneumonia", 2: "COVID-19"}


def read_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None,
                     names=["filename", "label", "xmin", "ymin", "xmax", "ymax"])
    df["split"] = re.search(r"(train|val|test)", path.name).group(1)
    return df


def source_of(fname: str) -> str:
    return re.match(r"^[A-Za-z]+", fname).group(0) if re.match(r"^[A-Za-z]", fname) else "other"


def patient_guess(fname: str) -> str:
    stem = Path(fname).stem
    return re.sub(r"[_-]?\d+$", "", stem)  # drop the trailing slice index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/covidxct")
    d = Path(ap.parse_args().dir)
    files = sorted(d.glob("*COVIDx*CT*.txt"))
    if not files:
        raise SystemExit(f"No split files in {d}. Files there: {[p.name for p in d.iterdir()]}")
    df = pd.concat([read_split(f) for f in files], ignore_index=True)
    df["class"] = df["label"].map(CLASSES)
    df["source"] = df["filename"].map(source_of)
    df["patient"] = df["filename"].map(patient_guess)

    print("Split files:", [f.name for f in files])
    print("\nExample lines:\n", df.head(3).to_string(index=False))
    print("\nSlices per split x class:\n", pd.crosstab(df["split"], df["class"], margins=True))
    print("\nGuessed patients per split x class:\n",
          df.groupby(["split", "class"])["patient"].nunique().unstack(fill_value=0))
    print("\nFilename prefix (≈ source) x class, top 15:\n",
          pd.crosstab(df["source"], df["class"]).sort_values("COVID-19", ascending=False).head(15))
    print("\nExample filename per prefix:")
    for src, g in df.groupby("source"):
        print(f"  {src:<15} {g['filename'].iloc[0]}")
    leak = df.groupby("patient")["split"].nunique()
    print(f"\nGuessed patients appearing in >1 split: {(leak > 1).sum()} (should be ~0 if the guess is right)")

    meta = d / "metadata.csv"
    if meta.exists():
        m = pd.read_csv(meta)
        print("\nmetadata.csv columns:", list(m.columns))
        print(m.head(3).to_string(index=False))
        for col in m.columns:
            if "source" in col.lower():
                print(f"\n{col} value counts:\n", m[col].value_counts().head(20))


if __name__ == "__main__":
    main()

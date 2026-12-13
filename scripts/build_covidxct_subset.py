"""Build a Colab-sized, patient-level subset of COVIDx-CT (3A) with body crops.

Design (see README, "Step 2"):
  * TRAIN / VAL / TEST come from ONE source (CNCB: NCP = COVID-19, CP = Pneumonia, Normal = Normal),
    using the official patient-disjoint splits. Same hospitals and scanners for every class, so the model
    cannot separate classes by "which hospital is this from".
  * EXTERNAL test = COVID-CT-MD (Iran), which also has all 3 classes and is never used for training.
  * Each slice is cropped to the provided body bounding box, resized to --size and saved as PNG.
  * At most --slices-per-patient slices per patient, evenly spaced through the scan.

    python scripts/build_covidxct_subset.py --labels data/covidxct --zip /content/covidxct.zip \
        --out data/covidxct_subset --patients 250 60 60 --external-patients 60

Writes <out>/splits.csv with: path, filename, label (0 Normal, 1 Pneumonia, 2 COVID-19), split
(train/val/test/external), source, patient, group. Use --binary to keep only Normal (0) vs COVID-19 (1).
"""
from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

CLASS_NAMES = ["Normal", "Pneumonia", "COVID-19"]


def read_labels(label_dir: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(label_dir.glob("*_COVIDx_CT-3A.txt")):
        df = pd.read_csv(f, sep=r"\s+", header=None, names=["filename", "label", "xmin", "ymin", "xmax", "ymax"])
        df["official_split"] = f.name.split("_")[0]
        frames.append(df)
    if not frames:
        raise SystemExit(f"No *_COVIDx_CT-3A.txt files in {label_dir}")
    return pd.concat(frames, ignore_index=True)


def parse_source_patient(fname: str) -> tuple[str, str]:
    m = re.match(r"^(NCP|CP|Normal)_(\d+)_", fname)
    if m:
        return "CNCB", f"{m.group(1)}_{m.group(2)}"
    if fname.startswith("COVIDCTMD"):
        # e.g. COVIDCTMD-P002-IM0025.png; other classes may carry an extra tag before -IM<slice>
        return "COVID-CT-MD", re.sub(r"-IM\d+$", "", Path(fname).stem)
    stem = Path(fname).stem
    return re.match(r"^[A-Za-z]+", fname).group(0) if re.match(r"^[A-Za-z]", fname) else "other", \
        re.sub(r"[_-]?\d+$", "", stem)


def pick_slices(g: pd.DataFrame, k: int) -> pd.DataFrame:
    g = g.sort_values("filename")
    if len(g) <= k:
        return g
    idx = np.linspace(0, len(g) - 1, k).round().astype(int)
    return g.iloc[np.unique(idx)]


def sample_patients(df: pd.DataFrame, n: int, k: int, seed: int) -> pd.DataFrame:
    out = []
    for label, g in df.groupby("label"):
        patients = g["patient"].drop_duplicates().sample(frac=1, random_state=seed).tolist()[:n]
        sub = g[g["patient"].isin(patients)]
        out.extend(pick_slices(pg, k) for _, pg in sub.groupby("patient"))
    return pd.concat(out) if out else df.iloc[0:0]


class ImageSource:
    """Reads images by file name from a Kaggle zip (random access, no full extraction) or a folder."""

    def __init__(self, zip_path: str | None, images_dir: str | None):
        self.zf, self.index = None, {}
        if zip_path:
            self.zf = zipfile.ZipFile(zip_path)
            for name in self.zf.namelist():
                if name.lower().endswith(".png"):
                    self.index[name.rsplit("/", 1)[-1]] = name
        elif images_dir:
            for p in Path(images_dir).rglob("*.png"):
                self.index[p.name] = str(p)
        else:
            raise SystemExit("Give --zip or --images-dir")
        print(f"Indexed {len(self.index):,} images")

    def open(self, fname: str) -> Image.Image:
        loc = self.index[fname]
        if self.zf:
            return Image.open(io.BytesIO(self.zf.read(loc)))
        return Image.open(loc)


def sub_class(r) -> str:
    return getattr(r, "class")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/covidxct")
    ap.add_argument("--zip", default=None, help="Path to the downloaded Kaggle zip (not extracted)")
    ap.add_argument("--images-dir", default=None, help="Or: folder with extracted PNGs")
    ap.add_argument("--out", default="data/covidxct_subset")
    ap.add_argument("--patients", type=int, nargs=3, default=[250, 60, 60], metavar=("TRAIN", "VAL", "TEST"),
                    help="Max patients per class for train/val/test (from CNCB)")
    ap.add_argument("--external-patients", type=int, default=60, help="Max patients per class from COVID-CT-MD")
    ap.add_argument("--slices-per-patient", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--binary", action="store_true", help="Keep Normal vs COVID-19 only (labels 0/1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Only print the plan, read no images")
    ap.add_argument("--only", nargs="+", default=None, choices=["train", "val", "test", "external"],
                    help="Only (re)build these splits and merge them into an existing splits.csv")
    args = ap.parse_args()

    df = read_labels(Path(args.labels))
    sp = df["filename"].map(parse_source_patient)
    df["source"], df["patient"] = sp.str[0], sp.str[1]
    if args.binary:
        df = df[df["label"].isin([0, 2])].copy()
        df["label"] = (df["label"] == 2).astype(int)

    cncb = df[df["source"] == "CNCB"]
    parts = []
    for split, n in zip(["train", "val", "test"], args.patients):
        part = sample_patients(cncb[cncb["official_split"] == split], n, args.slices_per_patient, args.seed)
        parts.append(part.assign(split=split))
    ext = sample_patients(df[df["source"] == "COVID-CT-MD"], args.external_patients, args.slices_per_patient, args.seed)
    parts.append(ext.assign(split="external"))
    sub = pd.concat(parts, ignore_index=True)
    if args.only:
        sub = sub[sub["split"].isin(args.only)]

    names = ["Normal", "COVID-19"] if args.binary else CLASS_NAMES
    sub["class"] = sub["label"].map(dict(enumerate(names)))
    assert sub.groupby("patient")["split"].nunique().max() == 1, "patient leak across splits"
    print("Slices per split x class:\n", pd.crosstab(sub["split"], sub["class"]))
    print("\nPatients per split x class:\n", sub.groupby(["split", "class"])["patient"].nunique().unstack(fill_value=0))
    if args.dry_run:
        return

    src = ImageSource(args.zip, args.images_dir)
    out = Path(args.out)
    paths, missing = [], 0
    for r in tqdm(sub.to_dict("records"), desc="crop+resize"):
        r = argparse.Namespace(**r)
        dest = out / r.split / sub_class(r) / r.filename
        paths.append(str(dest))
        if dest.exists():
            continue
        if r.filename not in src.index:
            missing += 1
            paths[-1] = None
            continue
        img = src.open(r.filename).convert("L")
        w, h = img.size
        box = (max(0, r.xmin), max(0, r.ymin), min(w, r.xmax), min(h, r.ymax))
        if box[2] - box[0] > 10 and box[3] - box[1] > 10:
            img = img.crop(box)
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.resize((args.size, args.size), Image.BILINEAR).save(dest)
    sub["path"] = paths
    if missing:
        print(f"WARNING: {missing} images not found in the archive; dropped")
    sub = sub.dropna(subset=["path"])
    sub["group"] = sub["patient"]
    cols = ["path", "filename", "label", "class", "split", "source", "patient", "group"]
    sub = sub[cols]
    existing = out / "splits.csv"
    if args.only and existing.exists():
        old = pd.read_csv(existing)
        sub = pd.concat([old[~old["split"].isin(args.only)], sub], ignore_index=True)
    sub.to_csv(existing, index=False)
    print(f"Wrote {len(sub):,} images and {out / 'splits.csv'}")


if __name__ == "__main__":
    main()

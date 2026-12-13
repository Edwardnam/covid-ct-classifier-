"""Dataset indexing, patient-level splitting, transforms and DataLoaders."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# Folder name -> label. Matching is case-insensitive.
LABEL_DIRS = {"covid": 1, "non-covid": 0, "noncovid": 0, "non_covid": 0, "normal": 0}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- indexing
def index_images(data_dir: str | Path) -> pd.DataFrame:
    """Walk `data_dir/<class folder>/...` and return a DataFrame of (path, filename, label)."""
    data_dir = Path(data_dir)
    rows = []
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        label = LABEL_DIRS.get(class_dir.name.lower())
        if label is None:
            warnings.warn(f"Skipping unknown class folder: {class_dir.name}")
            continue
        for img in sorted(class_dir.rglob("*")):
            if img.suffix.lower() in IMG_EXTS:
                rows.append({"path": str(img), "filename": img.name, "label": label})
    if not rows:
        raise FileNotFoundError(f"No images found under {data_dir}. Did you run scripts/download_data.sh?")
    return pd.DataFrame(rows)


def derive_group_key(filename: str, label: int) -> str:
    """Fallback grouping when no patient IDs exist.

    The Kaggle release names files like 'Covid (123).png', which carries no patient info, so this
    effectively becomes one group per image. It exists so the pipeline still runs; replace it with a
    real patient mapping (see data/README.md) before trusting test metrics.
    """
    stem = Path(filename).stem
    # If filenames ever look like '<patient>_<slice>', group by the patient prefix.
    m = re.match(r"^(.+?)[_-]\d+$", stem)
    key = m.group(1) if m else stem
    return f"{label}:{key}"


def make_splits(
    df: pd.DataFrame,
    metadata_csv: str | Path | None = None,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign each image to train/val/test so that no patient appears in more than one split."""
    df = df.copy()
    if metadata_csv:
        meta = pd.read_csv(metadata_csv)
        if not {"filename", "patient_id"} <= set(meta.columns):
            raise ValueError("metadata CSV needs columns: filename, patient_id")
        df = df.merge(meta[["filename", "patient_id"]], on="filename", how="left")
        missing = df["patient_id"].isna().sum()
        if missing:
            raise ValueError(f"{missing} images have no patient_id in {metadata_csv}")
        df["group"] = df["label"].astype(str) + ":" + df["patient_id"].astype(str)
    else:
        df["group"] = [derive_group_key(f, l) for f, l in zip(df["filename"], df["label"])]
        if df["group"].nunique() > 0.5 * len(df):
            warnings.warn(
                "No patient IDs available: split is effectively image-level and may leak patients "
                "across train/val/test. Treat metrics as optimistic. See data/README.md.",
                stacklevel=2,
            )

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, groups=df["group"]))
    trainval = df.iloc[trainval_idx]
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    train_idx, val_idx = next(gss_val.split(trainval, groups=trainval["group"]))

    df["split"] = "test"
    df.loc[trainval.index[train_idx], "split"] = "train"
    df.loc[trainval.index[val_idx], "split"] = "val"

    # Sanity check: no group crosses splits.
    crossing = df.groupby("group")["split"].nunique()
    assert (crossing == 1).all(), "A patient/group appears in more than one split"
    return df


# --------------------------------------------------------------------------- transforms
def build_transforms(image_size: int = 224, train: bool = False) -> transforms.Compose:
    """Light augmentation only: CT slices have meaningful anatomy/orientation, so no heavy warps."""
    common_tail = [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if train:
        return transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=3),
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                *common_tail,
            ]
        )
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            *common_tail,
        ]
    )


# --------------------------------------------------------------------------- dataset
class CTSliceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)


def build_loaders(splits_csv: str | Path, image_size: int, batch_size: int, num_workers: int = 2,
                  splits: tuple[str, ...] | None = None):
    df = pd.read_csv(splits_csv)
    loaders = {}
    for split in splits or ("train", "val", "test"):
        part = df[df["split"] == split]
        ds = CTSliceDataset(part, build_transforms(image_size, train=(split == "train")))
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def class_weights(splits_csv: str | Path) -> torch.Tensor:
    """Inverse-frequency weights from the training split (dataset is roughly balanced, but be safe)."""
    df = pd.read_csv(splits_csv)
    counts = np.bincount(df.loc[df["split"] == "train", "label"], minlength=2).astype(float)
    w = counts.sum() / (2 * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)

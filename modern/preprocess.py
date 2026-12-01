# Balance the classes using tiered class-aware data augmentation. 
# This is a simple implementation of the method described in the paper "Class-Balanced Loss Based on Effective Number of Samples" (https://arxiv.org/abs/1901.05555). 
# The idea is to augment the data for classes with fewer samples more aggressively than for classes with more samples.
# https://www.kaggle.com/code/alipakzad/traffic-signs-classification-cnn-vs-vgg-effnet

"""
preprocess.py - data preparation for GTSRB (43 classes, 32x32 crops).

What this file does
-------------------
1. Builds a reproducible train / val / test split and saves it to split.csv.
2. Balances the TRAIN set only, using tiered class-aware augmentation:
   rare classes are oversampled up to a target size and receive stronger
   augmentation than common classes. Val and test keep their natural class
   distribution so the metrics stay honest.
3. Computes normalisation statistics from the (un-augmented) train set and
   saves them to norm.json so predict.py can apply the identical transform.
4. Exposes get_loaders() for train.py / predict.py.

Also provides class_balanced_weights(), the loss re-weighting from Cui et al.
(2019, "Class-Balanced Loss Based on Effective Number of Samples"), as an
optional extra to combine with / compare against the augmentation approach.

NOTE: horizontal flips are deliberately NOT used - they turn "turn left" into
"turn right" and change the class.
"""

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

#config
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "clean_dataset"
LABELS_CSV = DATA_DIR / "labels.csv"
PATH_COL = "Path"          # column with the image path (relative to DATA_DIR, or absolute)
LABEL_COL = "ClassId"      # column with the integer class id 0..42
SPLIT_CSV = DATA_DIR / "split.csv"
NORM_JSON = DATA_DIR / "norm.json"

NUM_CLASSES = 43
IMG_SIZE = 32
SEED = 42

TEST_FRAC = 0.20           # only used if labels.csv has no 'split' column
VAL_FRAC = 0.10            # fraction of the remaining train pool used for validation

# Tier thresholds: class tier depends on count / max_count.
#   ratio >= TIER_HI  -> tier 0 (common)  : light augmentation
#   ratio >= TIER_LO  -> tier 1 (medium)  : medium augmentation
#   otherwise         -> tier 2 (rare)    : heavy augmentation
TIER_HI = 0.60
TIER_LO = 0.30
MAX_OVERSAMPLE = 8         # never repeat a class more than this many times (limits overfitting)


#split
def _group_ids(df: pd.DataFrame) -> pd.Series:
    """
    Group id = physical sign (track). GTSRB frames of one sign look nearly
    identical, so they must not be split across train and val/test.

    Uses a 'group' column if present, else tries to parse 'XXXXX_YYYYY' from the
    filename (track_frame). Falls back to one group per image (with a warning).
    """
    if "group" in df.columns:
        return df["group"].astype(str)
    stems = df[PATH_COL].map(lambda p: Path(p).stem)
    parsed = stems.map(lambda s: re.match(r"^(\d+)_(\d+)$", s))
    if parsed.notna().all():
        return df[LABEL_COL].astype(str) + "_" + parsed.map(lambda m: m.group(1))
    warnings.warn(
        "Could not recover sign track ids from filenames - splitting per image. "
        "Near-duplicate frames may leak between train and val/test."
    )
    return pd.Series(np.arange(len(df)).astype(str), index=df.index)


def make_split(force: bool = False) -> pd.DataFrame:
    """Create (or load) split.csv with columns [path, label, split in {train,val,test}]."""
    if SPLIT_CSV.exists() and not force:
        return pd.read_csv(SPLIT_CSV)

    from sklearn.model_selection import StratifiedGroupKFold

    df = pd.read_csv(LABELS_CSV).reset_index(drop=True)
    groups = _group_ids(df)

    if "split" in df.columns:
        # Official GTSRB split preserved upstream: keep it as train / test.
        df["split"] = df["split"].replace({"training": "train", "testing": "test"})
        pool = df["split"] == "train"
    else:
        warnings.warn("No 'split' column in labels.csv: carving a test set from the pool. "
                      "Fix prepare.py to preserve the official test set if you can.")
        n_splits = round(1 / TEST_FRAC)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        _, test_idx = next(sgkf.split(df, df[LABEL_COL], groups))
        df["split"] = "train"
        df.loc[test_idx, "split"] = "test"
        pool = df["split"] == "train"

    # Carve validation out of the train pool (group-aware, stratified).
    pool_idx = df.index[pool]
    n_splits = round(1 / VAL_FRAC)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    _, val_rel = next(sgkf.split(pool_idx, df.loc[pool_idx, LABEL_COL], groups.loc[pool_idx]))
    df.loc[pool_idx[val_rel], "split"] = "val"

    out = df[[PATH_COL, LABEL_COL, "split"]]
    out.to_csv(SPLIT_CSV, index=False)
    return out


#tiered class-aware augmentation
def class_tiers(counts: np.ndarray) -> np.ndarray:
    """Assign each class a tier 0/1/2 (0 = common, 2 = rare) from its count."""
    ratio = counts / counts.max()
    return np.where(ratio >= TIER_HI, 0, np.where(ratio >= TIER_LO, 1, 2))


def _aug_ops(tier: int) -> list:
    """Augmentation ops for a tier. Stronger for rarer classes. No flips."""
    if tier == 0:   # common classes: gentle
        return [
            v2.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    if tier == 1:   # medium
        return [
            v2.RandomAffine(degrees=10, translate=(0.10, 0.10), scale=(0.90, 1.10), shear=3),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        ]
    return [        # tier 2: rare classes - aggressive
        v2.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.80, 1.20), shear=6),
        v2.RandomPerspective(distortion_scale=0.2, p=0.4),
        v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.02),
        v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.3),
    ]


def build_transforms(mean, std) -> dict:
    """One pipeline per tier (train) plus a plain eval pipeline."""
    tail = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    train = {t: v2.Compose(_aug_ops(t) + tail) for t in (0, 1, 2)}
    eval_tf = v2.Compose(tail)
    return {"train": train, "eval": eval_tf}


#datasets
def _load_images(paths) -> torch.Tensor:
    """Load all images into one uint8 tensor [N,3,H,W] (GTSRB 32x32 fits easily in RAM)."""
    arr = np.stack([
        np.asarray(Image.open(p if Path(p).is_absolute() else DATA_DIR / p)
                   .convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        for p in paths
    ])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


class EvalDataset(Dataset):
    """Val / test: natural distribution, no augmentation."""

    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


class BalancedTrainDataset(Dataset):
    """
    Train set balanced by tiered oversampling + augmentation.

    Each class is oversampled to `target` samples (capped at MAX_OVERSAMPLE
    repeats). Every sample is augmented with the pipeline of its class's tier,
    so duplicates of rare classes are all different.
    """

    def __init__(self, images, labels, transforms, seed=SEED):
        self.images, self.labels = images, labels
        self.tf = transforms["train"]
        rng = np.random.default_rng(seed)

        counts = np.bincount(labels, minlength=NUM_CLASSES)
        self.counts = counts
        self.tiers = class_tiers(counts)
        target = counts.max()

        idx = []
        for c in range(NUM_CLASSES):
            members = np.flatnonzero(labels == c)
            if len(members) == 0:
                continue
            n_target = min(target, len(members) * MAX_OVERSAMPLE)
            reps, rem = divmod(n_target, len(members))
            idx.append(np.tile(members, reps))
            idx.append(rng.choice(members, size=rem, replace=False))
        self.index = np.concatenate(idx)
        self.balanced_counts = np.bincount(labels[self.index], minlength=NUM_CLASSES)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        j = self.index[i]
        y = int(self.labels[j])
        return self.tf[int(self.tiers[y])](self.images[j]), y



#normalisation + loaders
def _compute_norm(train_images: torch.Tensor):
    x = train_images.float() / 255.0
    return x.mean(dim=(0, 2, 3)).tolist(), x.std(dim=(0, 2, 3)).tolist()


def get_norm():
    """Load saved mean/std (used by predict.py)."""
    d = json.loads(NORM_JSON.read_text())
    return d["mean"], d["std"]


def get_loaders(batch_size: int = 64, num_workers: int = 0):
    """
    Returns (train_loader, val_loader, test_loader).
    Batches are (images float [B,3,32,32], labels long [B]).
    train_loader is class-balanced + augmented; val/test are untouched.
    num_workers=0 is the safe default on Windows.
    """
    split = make_split()
    data = {}
    for name in ("train", "val", "test"):
        s = split[split["split"] == name]
        data[name] = (_load_images(s[PATH_COL].tolist()),
                      s[LABEL_COL].to_numpy(dtype=np.int64),
                      s[PATH_COL].tolist())

    mean, std = _compute_norm(data["train"][0])     # train only - no leakage
    NORM_JSON.write_text(json.dumps({"mean": mean, "std": std}))
    tfs = build_transforms(mean, std)

    train_ds = BalancedTrainDataset(data["train"][0], data["train"][1], tfs)
    val_ds = EvalDataset(data["val"][0], data["val"][1], tfs["eval"])
    test_ds = EvalDataset(data["test"][0], data["test"][1], tfs["eval"])

    return (
        DataLoader(train_ds, batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_ds, batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
    )



#class-balanced loss weights from the paper incorporated (option to use if we want it)
def class_balanced_weights(counts: np.ndarray, beta: float = 0.999) -> torch.Tensor:
    """
    Per-class loss weights from the 'effective number of samples':
        E_n = (1 - beta^n) / (1 - beta),   w_c  ∝  1 / E_{n_c}
    Normalised so the weights sum to NUM_CLASSES. Pass to nn.CrossEntropyLoss(weight=...).
    Use on the RAW train counts if you train WITHOUT oversampling; if you use the
    balanced loader above, the data is already balanced and this is redundant.
    """
    counts = np.maximum(counts, 1)
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = 1.0 / eff
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


#sanity check
if __name__ == "__main__":
    split = make_split()
    print(split["split"].value_counts().to_string(), "\n")

    train_loader, val_loader, test_loader = get_loaders()
    ds = train_loader.dataset
    print(f"train: {ds.counts.sum()} real -> {len(ds)} balanced samples")
    print(f"{'class':>5} {'raw':>6} {'balanced':>9} {'tier':>5}")
    for c in range(NUM_CLASSES):
        print(f"{c:>5} {ds.counts[c]:>6} {ds.balanced_counts[c]:>9} {ds.tiers[c]:>5}")

    x, y = next(iter(train_loader))
    print("\nbatch:", tuple(x.shape), x.dtype, "| labels:", tuple(y.shape), y.dtype)
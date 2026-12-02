# Balance the classes using tiered class-aware data augmentation.
# Classes with fewer samples are oversampled and augmented more aggressively than classes with more samples.
# Reference for the approach: https://www.kaggle.com/code/alipakzad/traffic-signs-classification-cnn-vs-vgg-effnet
# Optional extra: class-balanced loss weights (Cui et al. 2019, https://arxiv.org/abs/1901.05555), which reweight the loss rather than the data.
# See the README for how the split and balancing work.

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
RAW_DIR = DATA_DIR.parent / "raw_dataset"   # original GTSRB csvs, used to rebuild split + sign ids
SPLIT_CSV = DATA_DIR / "split.csv"
NORM_JSON = DATA_DIR / "norm.json"

MIN_ROI = 32               # same ROI filter as data/prepare.py (TARGET_SIZE) - must match it
NUM_CLASSES = 43
IMG_SIZE = 32
SEED = 42

TEST_FRAC = 0.20           # only used if the official split can't be rebuilt (fallback)
VAL_FRAC = 0.10            # fraction of the train pool used for validation

# Tier thresholds: class tier depends on count / max_count.
#   ratio >= TIER_HI  -> tier 0 (common)  : light augmentation
#   ratio >= TIER_LO  -> tier 1 (medium)  : medium augmentation
#   otherwise         -> tier 2 (rare)    : heavy augmentation
TIER_HI = 0.60
TIER_LO = 0.30
MAX_OVERSAMPLE = 8         # never repeat a class more than this many times (limits overfitting)


#split
def _read_raw(name: str) -> pd.DataFrame:
    """Read raw_dataset/Train.csv or Test.csv."""
    # File case differs between machines, so try both spellings.
    for fname in (f"{name.capitalize()}.csv", f"{name.lower()}.csv"):
        if (RAW_DIR / fname).exists():
            return pd.read_csv(RAW_DIR / fname)
    raise FileNotFoundError(f"{name}.csv not found in {RAW_DIR}")


def _recover_split(df: pd.DataFrame):
    """Rebuild (split, group) for labels.csv from the raw csvs, or return None."""
    # prepare.py only saves Path and ClassId, so we redo its ROI filter on the raw csvs.
    try:
        raw = []
        for name in ("train", "test"):
            r = _read_raw(name)
            w, h = r["Roi.X2"] - r["Roi.X1"], r["Roi.Y2"] - r["Roi.Y1"]
            raw.append(r.loc[(w >= MIN_ROI) & (h >= MIN_ROI)].copy())
    except (FileNotFoundError, KeyError) as e:
        warnings.warn(f"Could not rebuild split from raw csvs ({e}).")
        return None

    # prepare.py stacks filtered train then filtered test, so row number i = image_{i}.png.
    n_train = len(raw[0])
    raw = pd.concat(raw, ignore_index=True)

    # Pull i out of every image filename.
    idx = df[PATH_COL].str.extract(r"image_(\d+)\.png")[0]
    if idx.isna().any() or int(idx.max()) >= len(raw):
        warnings.warn("labels.csv filenames don't match the raw csvs - cannot rebuild split.")
        return None
    idx = idx.astype(int).to_numpy()

    # Sanity check: the class of every recovered row must match labels.csv.
    if not (raw.loc[idx, "ClassId"].to_numpy() == df[LABEL_COL].to_numpy()).all():
        warnings.warn("Class ids from the raw csvs disagree with labels.csv "
                      "(ROI filter or file order changed?) - cannot rebuild split.")
        return None

    # Rows before n_train came from the official train set, the rest from the official test set.
    split = np.where(idx < n_train, "train", "test")

    # Train group = class_track from the original filename (00020_00007_00012 -> 00020_00007).
    # Test images have no tracks, so each one is its own group.
    stems = raw.loc[idx, "Path"].map(lambda p: Path(p).stem).to_numpy()
    group = np.where(split == "train",
                     ["_".join(s.split("_")[:2]) for s in stems],
                     [f"test_{i}" for i in idx])
    return split, group


def _group_ids(df: pd.DataFrame) -> pd.Series:
    """One id per physical sign, so its near-identical frames stay in the same split."""
    # Normal case: make_split already filled the 'group' column.
    if "group" in df.columns:
        return df["group"].astype(str)

    # Fallback: parse class_track_frame or track_frame from the filename.
    stems = df[PATH_COL].map(lambda p: Path(p).stem)
    m3 = stems.map(lambda s: re.match(r"^(\d+)_(\d+)_(\d+)$", s))
    m2 = stems.map(lambda s: re.match(r"^(\d+)_(\d+)$", s))
    if m3.notna().all():
        return m3.map(lambda m: f"{m.group(1)}_{m.group(2)}")
    if m2.notna().all():
        return df[LABEL_COL].astype(str) + "_" + m2.map(lambda m: m.group(1))

    # Last resort: one group per image (frames of the same sign may leak across splits).
    warnings.warn(
        "Could not recover sign track ids - splitting per image. "
        "Near-duplicate frames may leak between train and val/test."
    )
    return pd.Series(np.arange(len(df)).astype(str), index=df.index)


def make_split(force: bool = False) -> pd.DataFrame:
    """Create (or load) split.csv with columns [Path, ClassId, split in {train,val,test}]."""
    # Reuse split.csv unless labels.csv is newer (i.e. prepare.py was re-run).
    if SPLIT_CSV.exists() and not force and SPLIT_CSV.stat().st_mtime >= LABELS_CSV.stat().st_mtime:
        return pd.read_csv(SPLIT_CSV)

    from sklearn.model_selection import StratifiedGroupKFold

    # Load labels and rebuild the official split + sign ids if they aren't in the file.
    df = pd.read_csv(LABELS_CSV).reset_index(drop=True)
    if "split" not in df.columns:
        rebuilt = _recover_split(df)
        if rebuilt is not None:
            df["split"], df["group"] = rebuilt
    groups = _group_ids(df)

    if "split" in df.columns:
        # Keep the official test set as the test set.
        df["split"] = df["split"].replace({"training": "train", "testing": "test"})
        pool = df["split"] == "train"
    else:
        # Fallback: carve a test set out of the pool, split by sign.
        warnings.warn("No official split available: carving a test set from the pool. "
                      "Check that raw_dataset/Train.csv and Test.csv exist and match labels.csv.")
        n_splits = round(1 / TEST_FRAC)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        _, test_idx = next(sgkf.split(df, df[LABEL_COL], groups))
        df["split"] = "train"
        df.loc[test_idx, "split"] = "test"
        pool = df["split"] == "train"

    # Carve validation out of the train pool: stratified by class, grouped by sign.
    pool_idx = df.index[pool]
    n_splits = round(1 / VAL_FRAC)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    _, val_rel = next(sgkf.split(pool_idx, df.loc[pool_idx, LABEL_COL], groups.loc[pool_idx]))
    df.loc[pool_idx[val_rel], "split"] = "val"

    # Save so every model (modern and traditional) can use the same split.
    out = df[[PATH_COL, LABEL_COL, "split"]]
    out.to_csv(SPLIT_CSV, index=False)
    return out


#tiered class-aware augmentation
def class_tiers(counts: np.ndarray) -> np.ndarray:
    """Tier 0/1/2 per class (0 = common, 2 = rare)."""
    # Compare each class to the biggest one.
    ratio = counts / counts.max()
    return np.where(ratio >= TIER_HI, 0, np.where(ratio >= TIER_LO, 1, 2))


def _aug_ops(tier: int) -> list:
    """Augmentations for a tier: stronger for rarer classes, never flips."""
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
    """One train pipeline per tier, plus a plain pipeline for val/test."""
    # Every pipeline ends by scaling to [0,1] and normalising.
    tail = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    train = {t: v2.Compose(_aug_ops(t) + tail) for t in (0, 1, 2)}
    eval_tf = v2.Compose(tail)
    return {"train": train, "eval": eval_tf}


#datasets
def _load_images(paths) -> torch.Tensor:
    """Load images into one uint8 tensor [N,3,H,W]."""
    # 32x32 images are small enough to keep all in RAM.
    arr = np.stack([
        np.asarray(Image.open(p if Path(p).is_absolute() else DATA_DIR / p)
                   .convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        for p in paths
    ])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


class EvalDataset(Dataset):
    """Val / test: natural class distribution, no augmentation."""

    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        # Only normalise, nothing random.
        return self.transform(self.images[i]), int(self.labels[i])


class BalancedTrainDataset(Dataset):
    """Train set: oversampled to balance classes, augmented by class tier."""

    def __init__(self, images, labels, transforms, seed=SEED, balance=True):
        self.images, self.labels = images, labels
        self.tf = transforms["train"]
        rng = np.random.default_rng(seed)

        # Count images per class.
        counts = np.bincount(labels, minlength=NUM_CLASSES)
        self.counts = counts

        # balance=False is the ablation baseline: raw distribution, light augmentation only.
        if not balance:
            self.tiers = np.zeros(NUM_CLASSES, dtype=int)
            self.index = np.arange(len(labels))
            self.balanced_counts = counts
            return

        # Rarer classes get a higher tier (stronger augmentation).
        self.tiers = class_tiers(counts)
        target = counts.max()    # oversample every class up to the biggest class size

        idx = []
        for c in range(NUM_CLASSES):
            members = np.flatnonzero(labels == c)
            if len(members) == 0:
                continue
            # Repeat the class's images to reach the target, capped at MAX_OVERSAMPLE repeats.
            n_target = min(target, len(members) * MAX_OVERSAMPLE)
            reps, rem = divmod(n_target, len(members))
            idx.append(np.tile(members, reps))                          # whole repeats
            idx.append(rng.choice(members, size=rem, replace=False))    # random top-up
        self.index = np.concatenate(idx)
        self.balanced_counts = np.bincount(labels[self.index], minlength=NUM_CLASSES)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        # Augment on the fly with the pipeline of this image's class tier, so repeats all differ.
        j = self.index[i]
        y = int(self.labels[j])
        return self.tf[int(self.tiers[y])](self.images[j]), y


#normalisation + loaders
def _compute_norm(train_images: torch.Tensor):
    """Per-channel mean and std of the un-augmented train images."""
    x = train_images.float() / 255.0
    return x.mean(dim=(0, 2, 3)).tolist(), x.std(dim=(0, 2, 3)).tolist()


def get_norm():
    """Load the saved mean/std (use the same ones at predict time)."""
    d = json.loads(NORM_JSON.read_text())
    return d["mean"], d["std"]


def get_loaders(batch_size: int = 64, num_workers: int = 0, balance: bool = True):
    """Return (train_loader, val_loader, test_loader); balance=False gives the ablation baseline."""
    # Load the split and read the images of each part into memory.
    split = make_split()
    data = {}
    for name in ("train", "val", "test"):
        s = split[split["split"] == name]
        data[name] = (_load_images(s[PATH_COL].tolist()),
                      s[LABEL_COL].to_numpy(dtype=np.int64),
                      s[PATH_COL].tolist())

    # Normalisation stats come from train only, so nothing leaks from val/test.
    mean, std = _compute_norm(data["train"][0])
    NORM_JSON.write_text(json.dumps({"mean": mean, "std": std}))
    tfs = build_transforms(mean, std)

    # Only train is balanced and augmented; val/test keep their natural distribution.
    train_ds = BalancedTrainDataset(data["train"][0], data["train"][1], tfs, balance=balance)
    val_ds = EvalDataset(data["val"][0], data["val"][1], tfs["eval"])
    test_ds = EvalDataset(data["test"][0], data["test"][1], tfs["eval"])

    # val/test are not shuffled, so predictions stay in the same order as split.csv.
    return (
        DataLoader(train_ds, batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_ds, batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
    )


#class-balanced loss weights from the paper incorporated (option to use if we want it)
def class_balanced_weights(counts: np.ndarray, beta: float = 0.999) -> torch.Tensor:
    """Per-class loss weights from the effective number of samples (Cui et al. 2019)."""
    # Effective number of samples grows more slowly than the raw count.
    counts = np.maximum(counts, 1)
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    # Weight is the inverse, scaled so the weights sum to the number of classes.
    w = 1.0 / eff
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


#sanity check
if __name__ == "__main__":
    # Show the split sizes.
    split = make_split()
    print(split["split"].value_counts().to_string(), "\n")

    # Show class counts before and after balancing, with each class's tier.
    train_loader, val_loader, test_loader = get_loaders()
    ds = train_loader.dataset
    print(f"train: {ds.counts.sum()} real -> {len(ds)} balanced samples")
    print(f"{'class':>5} {'raw':>6} {'balanced':>9} {'tier':>5}")
    for c in range(NUM_CLASSES):
        print(f"{c:>5} {ds.counts[c]:>6} {ds.balanced_counts[c]:>9} {ds.tiers[c]:>5}")

    # Check one batch has the expected shapes.
    x, y = next(iter(train_loader))
    print("\nbatch:", tuple(x.shape), x.dtype, "| labels:", tuple(y.shape), y.dtype)
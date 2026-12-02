# Balance the classes using tiered class-aware data augmentation (modern methods only).
# Classes with fewer samples are oversampled and augmented more aggressively than classes with more samples.
# Reference for the approach: https://www.kaggle.com/code/alipakzad/traffic-signs-classification-cnn-vs-vgg-effnet

# Usage (images: uint8 array/tensor [N,32,32,3] or [N,3,32,32], values 0-255; labels: ints 0-42):
#   x_train, y_train = augment(X, y)      # balanced + augmented -> pass to train(x_train, y_train)
#   x_test = prepare(Y)                   # same format, no augmentation -> pass to predict(model, x_test)

import numpy as np
import torch
from torchvision.transforms import v2

#config
NUM_CLASSES = 43
SEED = 42
TIER_HI, TIER_LO = 0.60, 0.30   # class size / largest class size: >= HI common, >= LO medium, else rare
MAX_OVERSAMPLE = 8              # a class never grows to more than this many times its real size


#helpers
def _to_nchw(images) -> torch.Tensor:
    """Accept numpy or tensor images in [N,32,32,3] or [N,3,32,32] and return a uint8 [N,3,32,32] tensor."""
    x = torch.as_tensor(np.asarray(images))
    assert x.dtype == torch.uint8, "images must be uint8 (0-255)"
    # Channels-last (e.g. from cv2) -> channels-first (what PyTorch expects).
    return (x.permute(0, 3, 1, 2) if x.shape[-1] == 3 else x).contiguous()


def prepare(images) -> torch.Tensor:
    """Convert images to float [N,3,32,32] in 0-1. Use this for test data (no augmentation)."""
    return _to_nchw(images).float() / 255.0


#tiered class-aware augmentation
def class_tiers(counts: np.ndarray) -> np.ndarray:
    """Tier per class: 0 = common, 1 = medium, 2 = rare."""
    ratio = counts / counts.max()
    return np.where(ratio >= TIER_HI, 0, np.where(ratio >= TIER_LO, 1, 2))


def extra_per_class(counts: np.ndarray) -> np.ndarray:
    """How many augmented copies each class needs to reach the largest class size (capped)."""
    return np.minimum(counts.max(), counts * MAX_OVERSAMPLE) - counts


def aug_ops(tier: int) -> list:
    """Augmentations for a tier: stronger for rarer classes, never flips (left and right signs differ)."""
    if tier == 0:   # common classes: gentle
        return [v2.RandomAffine(5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                v2.ColorJitter(brightness=0.2, contrast=0.2)]
    if tier == 1:   # medium
        return [v2.RandomAffine(10, translate=(0.10, 0.10), scale=(0.90, 1.10), shear=3),
                v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)]
    return [v2.RandomAffine(15, translate=(0.15, 0.15), scale=(0.80, 1.20), shear=6),   # rare: strongest
            v2.RandomPerspective(distortion_scale=0.2, p=0.4),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            v2.RandomApply([v2.GaussianBlur(3, sigma=(0.1, 0.8))], p=0.15)]


def augment(images, labels):
    """Return (x, y): every real image unchanged plus augmented copies so all classes are balanced."""
    images, labels = _to_nchw(images), np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    tiers, extra = class_tiers(counts), extra_per_class(counts)
    tfs = {t: v2.Compose(aug_ops(t)) for t in (0, 1, 2)}
    rng = np.random.default_rng(SEED)

    # Start with all the real images, untouched.
    xs, ys = [images], [labels]
    for c in range(NUM_CLASSES):
        if extra[c] == 0 or counts[c] == 0:
            continue
        # Pick random real images of this class and augment them with this class's tier.
        picks = rng.choice(np.flatnonzero(labels == c), size=extra[c])
        xs.append(torch.stack([tfs[int(tiers[c])](images[j]) for j in picks]))
        ys.append(np.full(extra[c], c, dtype=np.int64))

    # Convert to float 0-1, the same format prepare() gives the test data.
    return torch.cat(xs).float() / 255.0, torch.from_numpy(np.concatenate(ys))
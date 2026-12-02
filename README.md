# GTSRB Dataset
# Authors: Aadi Deepchand, Joseph Williams, Sophia Advincula, Lacksha Jeyabraba

## Modern pipeline: `modern/preprocess.py`

Prepares the GTSRB data for the neural networks. Run `python modern/preprocess.py` to check the split and class counts.

### Split
- `data/prepare.py` only saves `Path` and `ClassId`, so the official split is rebuilt from `data/raw_dataset/Train.csv` and `Test.csv`.
- Image `image_{i}.png` is row `i` of the filtered train rows followed by the filtered test rows, which says whether it came from train or test.
- The official test set is kept as the test set.
- Validation (10%) is taken from train, grouped by physical sign, so near-identical frames of one sign never appear in both train and val.
- The result is saved to `data/clean_dataset/split.csv`. Traditional methods should use it too, so every method is scored on the same test set.
- If the raw CSVs are missing or don't match `labels.csv`, it warns and falls back to a random test split.

### Class balancing (train set only)
- Each class is tiered by its size relative to the largest class: common, medium or rare.
- Rare classes are oversampled up to the largest class size (max 8 repeats) and get stronger augmentation.
- Augmentation is applied on the fly, so repeats of an image all differ. No horizontal flips, since they swap left and right signs.
- Val and test keep their natural class distribution.
- `get_loaders(balance=False)` gives the unbalanced baseline for the ablation.

### Other outputs
- `norm.json` holds the train-set mean and std, so val, test and prediction use the same normalisation.
- `class_balanced_weights()` gives optional loss weights (Cui et al. 2019). Use them with `balance=False`, not on top of the balanced loader.

### Usage
```python
from preprocess import get_loaders
train_loader, val_loader, test_loader = get_loaders(batch_size=64, balance=True)
```
Batches are `(images [B,3,32,32] float, labels [B] long)`.

### Notes
- `MIN_ROI` must match `TARGET_SIZE` in `data/prepare.py`.
- Keep `data/raw_dataset/Train.csv` and `Test.csv`.
- If `prepare.py` is re-run, `split.csv` rebuilds automatically.
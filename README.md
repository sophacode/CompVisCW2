# GTSRB Dataset
# Authors: Aadi Deepchand, Joseph Williams, Sophia Advincula, Lacksha Jeyabraba

## Modern pipeline: `modern/preprocess.py`

Turns the training data X into a balanced, augmented set X' for the neural network. It does not split the data (the testing suite does) and test data is never augmented.

### How it works
- Each class is tiered by its size relative to the largest class: common, medium or rare.
- Every real image is kept unchanged. Rare classes then get extra augmented copies until they reach the largest class size (a class never grows past 8x its real size).
- Rarer classes get stronger augmentation. No horizontal flips, since they swap left and right signs.
- Images are returned as float 0-1, `[N,3,32,32]`. Train and test use the same format (`prepare()` for test).

### Usage
Images are `uint8` (0-255), `[N,32,32,3]` or `[N,3,32,32]`; labels are ints 0-42.
```python
from preprocess import augment, prepare

x_train, y_train = augment(X, y)   # train part only -> train(x_train, y_train)
x_test = prepare(Y)                # test part: no augmentation -> predict(model, x_test)
```

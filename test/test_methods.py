import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import StratifiedKFold
from itertools import count

# Import the two methods to test against each other
from modern.model import train as train_m, predict as predict_m
# from traditional.joe import train as train_t, classify as predict_t

# Path containing the dataset to use for testing
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "clean_dataset"

# Import the dataset and labels to use for testing
data = pd.read_csv(DATA_DIR / "labels.csv")
paths = [str(DATA_DIR / p) for p in data["Path"]]

# Load the dataset into memory as a numpy array of images and a numpy array of labels
X = np.empty((len(paths), 32, 32, 3), dtype=np.uint8)
Y = data['ClassId'].to_numpy()
load_image = lambda item: X.__setitem__(item[0], cv2.imread(item[1]))
with ThreadPoolExecutor() as pool:
    images = list(tqdm(pool.map(load_image, enumerate(paths), chunksize=32), total=len(paths), desc="Loading images", unit="images"))

# Function to process a single fold of the stratified k-fold split
scores = {"modern": [], "traditional": []}
counter = count()
def process_fold(fold_data):
    train_idx, test_idx = fold_data
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_test, Y_test = X[test_idx], Y[test_idx]

    # Test the modern method
    m_model = train_m(X_train, Y_train, force_train=True, fold_info=(K,next(counter)))
    m_preds = predict_m(m_model, X_test).argmax(dim=1).cpu().numpy()
    scores["modern"].append(np.mean(m_preds == Y_test))

    # Test the traditional method
    #t_model = train_t(X_train, Y_train)
    #t_preds = predict_t(t_model, X_test)
    scores["traditional"].append(0)

# Perform a stratified k-fold split of the dataset
K = 10
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)
with ThreadPoolExecutor(max_workers=2) as pool:
    results = list(pool.map(process_fold, skf.split(X, Y)))
print(f"Mean Accuracy | Modern: {np.mean(scores['modern']):.4f} | ", f"Traditional: {np.mean(scores['traditional']):.4f}")
"""
traditional/joe.py

Traditional Computer Vision pipeline for GTSRB Traffic Sign Classification.
Handles HOG and Spatial LBP feature extraction, integration with Soph's CLAHE
preprocessing and HSV colour histograms, PCA dimensionality reduction, and
classical ML classification (LinearSVC and Random Forest).
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from traditional.preprocess import apply_clahe, extract_hsv_histogram
except ImportError:
    from preprocess import apply_clahe, extract_hsv_histogram


# ===========================================================================
# 1. PREPROCESSING WRAPPER & FEATURE EXTRACTION FUNCTIONS
# ===========================================================================

def apply_clahe_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Apply Soph's HSV-V CLAHE and convert back to 3-channel BGR."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv_clahe = apply_clahe(hsv)
    return cv2.cvtColor(hsv_clahe, cv2.COLOR_HSV2BGR)


def extract_hog(img_bgr: np.ndarray) -> np.ndarray:
    """
    Convert a single 32x32 BGR image array to grayscale and extract its
    1D Histogram of Oriented Gradients (HOG) feature vector.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),   # 32x32 image -> 4x4 grid of cells
        cells_per_block=(2, 2),   # 3x3 overlapping blocks -> 324 features
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features


def extract_lbp(img_bgr: np.ndarray, cell_size: int = 8) -> np.ndarray:
    """
    Convert a 32x32 BGR image to grayscale, compute uniform Local Binary Patterns
    (P=8, R=1), and return concatenated 10-bin normalized histograms over a 4x4 grid
    (16 cells x 10 bins = 160 features).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")

    h, w = lbp.shape
    cell_hists = []
    for y in range(0, h, cell_size):
        for x in range(0, w, cell_size):
            cell = lbp[y : y + cell_size, x : x + cell_size]
            # Uniform LBP with P=8 produces integer codes 0..9 (10 bins)
            hist, _ = np.histogram(cell.ravel(), bins=10, range=(0, 10))
            hist = hist.astype(np.float32) / (hist.sum() + 1e-7)
            cell_hists.append(hist)

    return np.concatenate(cell_hists)


def extract_features_batch(
    images: list[np.ndarray] | np.ndarray,
    use_preprocessing: bool = False,
    use_hog: bool = True,
    use_lbp: bool = False,
    use_hsv: bool = False,
) -> np.ndarray:
    """
    Extract a 2D feature matrix (num_images, num_features) from a collection
    of BGR image arrays. Boolean flags control each ablation component.
    """
    if not (use_hog or use_lbp or use_hsv):
        raise ValueError("At least one feature extractor (use_hog, use_lbp, use_hsv) must be True.")

    feature_list = []

    for img in images:
        processed_img = img

        # Hook 1: Soph's CLAHE contrast enhancement (keeps 3-channel BGR)
        if use_preprocessing:
            processed_img = apply_clahe_bgr(img)

        parts = []

        # Feature 1: Shape / Edge orientations (HOG)
        if use_hog:
            parts.append(extract_hog(processed_img))

        # Feature 2: Local micro-texture (Spatial LBP)
        if use_lbp:
            parts.append(extract_lbp(processed_img))

        # Hook 2: Soph's 3D HSV colour histogram (8x8x8 = 512 features)
        if use_hsv:
            parts.append(extract_hsv_histogram(processed_img))

        feature_list.append(np.concatenate(parts))

    return np.array(feature_list, dtype=np.float32)


# ===========================================================================
# 2. MODEL PIPELINE BUILDER
# ===========================================================================

def build_pipeline(model_type: str = "linear_svc") -> Pipeline:
    """
    Build a scikit-learn Pipeline that chains Standardization, PCA, and a
    classical classifier to prevent data leakage and keep training clean.
    """
    if model_type == "linear_svc":
        classifier = LinearSVC(
            random_state=42,
            max_iter=2000,
            dual="auto",
        )
    elif model_type == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,  # Uses all available CPU cores for faster training
        )
    else:
        raise ValueError(f"Unsupported model_type: '{model_type}'. Use 'linear_svc' or 'random_forest'.")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
        ("clf", classifier),
    ])
    return pipeline


# ===========================================================================
# 3. EXTERNAL INTERFACE (FOR AADI'S TESTING SUITE)
# ===========================================================================

def train(
    X_train_imgs: list[np.ndarray] | np.ndarray,
    y_train: np.ndarray,
    model_type: str = "linear_svc",
    use_preprocessing: bool = False,
    use_hog: bool = True,
    use_lbp: bool = False,
    use_hsv: bool = False,
) -> Pipeline:
    """
    Extract features from training images, fit the classical pipeline,
    and return the trained model object.
    """
    X_train_feats = extract_features_batch(
        X_train_imgs,
        use_preprocessing=use_preprocessing,
        use_hog=use_hog,
        use_lbp=use_lbp,
        use_hsv=use_hsv,
    )
    model = build_pipeline(model_type=model_type)
    model.fit(X_train_feats, y_train)
    return model


def classify(
    model: Pipeline,
    X_test_imgs: list[np.ndarray] | np.ndarray,
    use_preprocessing: bool = False,
    use_hog: bool = True,
    use_lbp: bool = False,
    use_hsv: bool = False,
) -> np.ndarray:
    """
    Extract features from unseen test images using the same settings as
    training, and return predicted ClassIds.
    """
    X_test_feats = extract_features_batch(
        X_test_imgs,
        use_preprocessing=use_preprocessing,
        use_hog=use_hog,
        use_lbp=use_lbp,
        use_hsv=use_hsv,
    )
    return model.predict(X_test_feats)


# ===========================================================================
# 4. LOCAL HELPERS (FOR INDEPENDENT TESTING & CSV EXPORT)
# ===========================================================================

def load_local_data(csv_path: Path, data_dir: Path):
    """
    Read labels.csv and load all corresponding 32x32 BGR images into memory.
    """
    df = pd.read_csv(csv_path)
    images, labels, paths = [], [], []

    for row in df.itertuples(index=False):
        img_path = data_dir / row.Path
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        images.append(img)
        labels.append(row.ClassId)
        paths.append(row.Path)

    return images, np.array(labels), np.array(paths)


def save_predictions(
    paths: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_csv: Path,
) -> None:
    """
    Save test image paths alongside ground-truth and predicted labels to CSV.
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame({
        "Path": paths,
        "true_label": y_true,
        "pred_label": y_pred,
    })
    results_df.to_csv(output_csv, index=False)
    print(f"Saved predictions to: {output_csv}")


# ===========================================================================
# 5. LOCAL EXECUTION BLOCK
# ===========================================================================

if __name__ == "__main__":
    # Resolve paths relative to CompVisCW2/traditional/joe.py
    ROOT_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = ROOT_DIR / "data" / "clean_dataset"
    LABELS_CSV = DATA_DIR / "labels.csv"
    OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

    print("Loading clean_dataset images into memory...")
    images, y, paths = load_local_data(LABELS_CSV, DATA_DIR)
    print(f"Loaded {len(images)} images.")

    # Local 80/20 stratified split for independent testing
    X_train_imgs, X_test_imgs, y_train, y_test, _, test_paths = train_test_split(
        images, y, paths, test_size=0.2, random_state=42, stratify=y
    )

    ablation_configs = [
        ("hsv_only",          {"use_preprocessing": False, "use_hog": False, "use_lbp": False, "use_hsv": True}),
        ("hog_plus_hsv",      {"use_preprocessing": False, "use_hog": True,  "use_lbp": False, "use_hsv": True}),
        ("hog_lbp_hsv",       {"use_preprocessing": False, "use_hog": True,  "use_lbp": True,  "use_hsv": True}),
        ("clahe_hog_lbp_hsv", {"use_preprocessing": True,  "use_hog": True,  "use_lbp": True,  "use_hsv": True}),
        ("clahe_hog_only",    {"use_preprocessing": True,  "use_hog": True,  "use_lbp": False, "use_hsv": False}),
    ]

    for exp_name, flags in ablation_configs:
        print(f"\n--- Running LinearSVC ({exp_name}) ---")
        fitted_model = train(
            X_train_imgs,
            y_train,
            model_type="linear_svc",
            **flags,
        )
        y_pred = classify(
            fitted_model,
            X_test_imgs,
            **flags,
        )

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        print(f"linear_svc ({exp_name}) -> Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")

        save_predictions(
            test_paths,
            y_test,
            y_pred,
            OUTPUT_DIR / f"linear_svc_{exp_name}.csv",
        )
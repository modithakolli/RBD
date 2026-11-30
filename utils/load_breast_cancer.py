"""Breast cancer (Wisconsin) dataset loader for RBD++ pipeline."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler


def load_breast_cancer(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load breast cancer CSV, return (X, y).

    y = 0 malignant (label==0 in file), 1 benign.
    Features are standard-scaled.
    """
    path = Path(path)
    df = pd.read_csv(path)
    y = df["label"].values.astype(int)
    X = df.drop(columns=["label"]).values.astype(float)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X, y


if __name__ == "__main__":
    base = Path(__file__).parent.parent / "data" / "raw"
    X, y = load_breast_cancer(base / "breast_cancer.csv")
    print(f"Breast cancer loaded: X={X.shape}, y={y.shape}, class_rate={y.mean():.2%}")

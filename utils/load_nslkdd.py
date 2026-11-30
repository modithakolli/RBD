"""NSL-KDD dataset loader for RBD++ pipeline."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 41 feature names (KDD Cup 1999 / NSL-KDD standard)
NSL_COLS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]


def load_nslkdd(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load NSL-KDD .txt file, return (X, y) arrays.

    y = 1 if attack, 0 if normal.
    Categorical columns are label-encoded.
    All features are standard-scaled.
    """
    path = Path(path)
    df = pd.read_csv(path, header=None, names=NSL_COLS)

    # Binary label: normal=0, attack=1
    y = (df["label"] != "normal").astype(int).values
    df = df.drop(columns=["label", "difficulty"])

    # Encode categoricals
    for col in CATEGORICAL:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    X = df.values.astype(float)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X, y


if __name__ == "__main__":
    base = Path(__file__).parent.parent / "data" / "raw"
    # Try to find the txt file in data/raw or fallback
    candidates = list(base.glob("KDDTrain+*.txt"))
    if not candidates:
        print("No KDDTrain+.txt found in data/raw/. Copy it there first.")
    else:
        X, y = load_nslkdd(candidates[0])
        print(f"NSL-KDD loaded: X={X.shape}, y={y.shape}, attack_rate={y.mean():.2%}")

"""
Loading and splitting the modeling dataset.

The target column, "Chance of Admit", is a continuous probability in [0, 1]
estimated by the original dataset's authors for each applicant (not a
binary accept/reject label). We model it two ways throughout this project:

  - as a regression target directly (RMSE / MAE / R^2), which is what the
    label actually is, and
  - binarized at 0.5 ("likely admit" vs "not") so we can also report the
    classification metrics (accuracy / precision / recall / F1 / ROC-AUC)
    that are the more familiar way to judge a chancing-style tool.

Both views are reported side by side in the results table -- neither one
alone is the "real" task.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "Admission_Predict_Ver1.1.csv"

FEATURES = [
    "GRE Score",
    "TOEFL Score",
    "University Rating",
    "SOP",
    "LOR",
    "CGPA",
    "Research",
]
TARGET = "Chance of Admit"
BINARY_THRESHOLD = 0.5
RANDOM_STATE = 42


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # The source CSV has trailing spaces on two header names ("LOR ",
    # "Chance of Admit ") and a "Serial No." column that's just a row index.
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=["Serial No."])
    return df


def load_split(test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Returns X_train, X_test, y_train, y_test, y_train_bin, y_test_bin."""
    df = load_raw()
    X = df[FEATURES]
    y = df[TARGET]
    y_bin = (y >= BINARY_THRESHOLD).astype(int)

    X_train, X_test, y_train, y_test, y_train_bin, y_test_bin = train_test_split(
        X, y, y_bin, test_size=test_size, random_state=random_state, stratify=y_bin
    )
    return X_train, X_test, y_train, y_test, y_train_bin, y_test_bin


def class_balance_note(y_bin: pd.Series) -> str:
    counts = y_bin.value_counts().sort_index()
    total = len(y_bin)
    return (
        f"{counts.get(1, 0)}/{total} ({counts.get(1, 0) / total:.0%}) above the "
        f"{BINARY_THRESHOLD} threshold"
    )

"""
Model evaluation: k-fold CV on the training split, then a single held-out
test-set score per model. Two metric families come out of the same
predictions:

  - regression metrics (RMSE, MAE, R^2) on the raw continuous prediction,
    since the label is genuinely continuous.
  - classification metrics (accuracy, precision, recall, F1, ROC-AUC) after
    binarizing both the true label and the prediction at BINARY_THRESHOLD,
    since a "would you get in" tool is usually judged as a yes/no call.

Nothing here is a second, separately-trained classifier -- both views come
from the one regression model's output, which is the honest way to report
a single continuous target two ways.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, cross_val_score

from src.data import BINARY_THRESHOLD, RANDOM_STATE

N_FOLDS = 5


def cross_validate(model, X_train, y_train, n_folds: int = N_FOLDS) -> tuple[float, float]:
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    neg_mse_scores = cross_val_score(
        model, X_train, y_train, cv=kf, scoring="neg_mean_squared_error"
    )
    rmse_scores = np.sqrt(-neg_mse_scores)
    return rmse_scores.mean(), rmse_scores.std()


def evaluate_model(name, model, X_train, X_test, y_train, y_test) -> dict:
    cv_rmse_mean, cv_rmse_std = cross_validate(model, X_train, y_train)

    model.fit(X_train, y_train)
    y_pred = np.clip(model.predict(X_test), 0.0, 1.0)

    y_test_bin = (y_test >= BINARY_THRESHOLD).astype(int)
    y_pred_bin = (y_pred >= BINARY_THRESHOLD).astype(int)

    row = {
        "Model": name,
        "CV RMSE (mean)": cv_rmse_mean,
        "CV RMSE (std)": cv_rmse_std,
        "Test RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test R2": r2_score(y_test, y_pred),
        "Accuracy": accuracy_score(y_test_bin, y_pred_bin),
        "Precision": precision_score(y_test_bin, y_pred_bin, zero_division=0),
        "Recall": recall_score(y_test_bin, y_pred_bin, zero_division=0),
        "F1": f1_score(y_test_bin, y_pred_bin, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test_bin, y_pred),
    }
    return row, y_pred


def run_all(models: dict, X_train, X_test, y_train, y_test) -> tuple[pd.DataFrame, dict]:
    rows = []
    predictions = {}
    for name, model in models.items():
        row, y_pred = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        rows.append(row)
        predictions[name] = y_pred
    results = pd.DataFrame(rows).set_index("Model")
    return results, predictions

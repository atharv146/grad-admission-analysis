"""
The four required visuals: model-comparison bar chart, SHAP summary plot,
calibration curve, feature correlation heatmap. Each function saves a PNG
to figures/ and returns the path.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


def plot_model_comparison(results: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    order = results["Test RMSE"].sort_values().index
    axes[0].barh(order, results.loc[order, "Test RMSE"], color="#4C72B0")
    axes[0].set_xlabel("Test RMSE (lower is better)")
    axes[0].set_title("Held-out RMSE by model")
    axes[0].invert_yaxis()

    order2 = results["ROC-AUC"].sort_values(ascending=False).index
    axes[1].barh(order2, results.loc[order2, "ROC-AUC"], color="#55A868")
    axes[1].set_xlabel("ROC-AUC (higher is better)")
    axes[1].set_xlim(0.5, 1.0)
    axes[1].set_title("Held-out ROC-AUC by model\n(binarized at 0.5 Chance of Admit)")
    axes[1].invert_yaxis()

    fig.suptitle("Model comparison on the held-out test set", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = FIGURES_DIR / "model_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax
    )
    ax.set_title("Feature correlation matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = FIGURES_DIR / "correlation_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_calibration(y_true_bin, y_pred_prob, n_bins: int = 6) -> Path:
    prob_true, prob_pred = calibration_curve(
        y_true_bin, np.clip(y_pred_prob, 0, 1), n_bins=n_bins, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(prob_pred, prob_true, "o-", color="#C44E52", label="Best model (held-out test set)")
    ax.set_xlabel("Mean predicted \"Chance of Admit\" in bin")
    ax.set_ylabel("Observed fraction admitted (>= 0.5) in bin")
    ax.set_title("Calibration curve", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    path = FIGURES_DIR / "calibration_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def compute_shap_values(pipeline, X_background: pd.DataFrame, X_explain: pd.DataFrame):
    """Returns a shap.Explanation for the fitted (scaler + model) pipeline."""
    scaler = pipeline.named_steps["scaler"]
    inner_model = pipeline.named_steps["model"]

    X_background_scaled = pd.DataFrame(
        scaler.transform(X_background), columns=X_background.columns
    )
    X_explain_scaled = pd.DataFrame(scaler.transform(X_explain), columns=X_explain.columns)

    if isinstance(inner_model, (RandomForestRegressor, XGBRegressor)):
        explainer = shap.TreeExplainer(inner_model)
        shap_values = explainer(X_explain_scaled)
    else:
        explainer = shap.Explainer(inner_model.predict, X_background_scaled)
        shap_values = explainer(X_explain_scaled)

    shap_values.feature_names = list(X_explain.columns)
    return shap_values


def plot_shap_summary(shap_values, model_name: str) -> Path:
    fig = plt.figure(figsize=(7.5, 5))
    shap.summary_plot(shap_values, show=False)
    fig = plt.gcf()
    fig.suptitle(f"SHAP feature importance -- {model_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = FIGURES_DIR / "shap_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

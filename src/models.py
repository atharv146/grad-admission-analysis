"""
The four models compared head-to-head, all predicting the same continuous
"Chance of Admit" target so they can be judged on identical folds and the
identical held-out test set.

  - linear_regression : the baseline. If a fancier model can't beat this,
    the fancier model isn't earning its complexity.
  - random_forest      : bagged trees, handles nonlinearity/interactions
    without much tuning.
  - xgboost            : gradient-boosted trees, usually the strongest
    tabular-data model at this dataset size.
  - neural_net         : a small MLP. Included to show the technique, not
    because a 500-row tabular dataset is where neural nets have an edge --
    the results table is expected to show it does NOT beat XGBoost, and
    that's a real, correct finding worth stating rather than hiding.

Every model is wrapped in a Pipeline with StandardScaler. Trees don't need
scaling, but applying it uniformly keeps every entry point identical and
costs nothing.
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

RANDOM_STATE = 42


def _scaler() -> StandardScaler:
    # keep pandas column names flowing through the pipeline so the fitted
    # estimator always sees the same input type at fit and predict time
    # (mixing numpy/DataFrame here is what triggers sklearn's "fitted
    # without feature names" warning).
    return StandardScaler().set_output(transform="pandas")


def build_models() -> dict:
    return {
        "Linear Regression": Pipeline(
            [
                ("scaler", _scaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", _scaler()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("scaler", _scaler()),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=300,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=RANDOM_STATE,
                        reg_lambda=1.0,
                    ),
                ),
            ]
        ),
        "Neural Network (MLP)": Pipeline(
            [
                ("scaler", _scaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(16, 8),
                        activation="relu",
                        alpha=1e-3,
                        max_iter=3000,
                        early_stopping=True,
                        n_iter_no_change=25,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

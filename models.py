"""
models.py
=========
Model definitions, GridSearchCV hyperparameter tuning, and training.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

# ── Model color palette (used by UI) ─────────────────────────────────────────
MODEL_COLORS = {
    "Logistic Regression": "#4C72B0",
    "Random Forest":       "#55A868",
    "XGBoost":             "#C44E52",
    "SVM":                 "#8172B3",
}

# ── Hyperparameter grids ──────────────────────────────────────────────────────
PARAM_GRIDS = {
    "Logistic Regression": {
        "C":       [0.001, 0.01, 0.1, 1, 10],
        "solver":  ["lbfgs", "liblinear"],
        "max_iter":[200, 500],
    },
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth":    [None, 5, 10],
        "min_samples_split": [2, 5],
    },
    "XGBoost": {
        "n_estimators":  [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth":     [3, 5],
    },
    "SVM": {
        "C":      [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "gamma":  ["scale", "auto"],
    },
}

# ── Base model factories ──────────────────────────────────────────────────────
def _base_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(class_weight="balanced", random_state=42),
        "Random Forest":       RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost":             XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0),
        "SVM":                 SVC(class_weight="balanced", probability=True, random_state=42),
    }


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
def train_all(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """
    Run GridSearchCV for every model.

    Returns dict:  { model_name: {"model": fitted, "best_params": {...}} }
    """
    base_models = _base_models()
    results     = {}

    for name, model in base_models.items():
        print(f"     Tuning {name} with GridSearchCV …")
        grid = GridSearchCV(
            model,
            PARAM_GRIDS[name],
            cv=5,
            scoring="f1",
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        results[name] = {
            "model":       grid.best_estimator_,
            "best_params": grid.best_params_,
            "best_cv_f1":  round(grid.best_score_, 4),
        }
        print(f"      Best params: {grid.best_params_}  CV F1={grid.best_score_:.4f}")

    return results


def predict_proba_all(trained: dict, X: np.ndarray) -> dict:
    """Return approval probability for each model."""
    return {
        name: float(info["model"].predict_proba(X)[0][1])
        for name, info in trained.items()
    }


def predict_all(trained: dict, X: np.ndarray) -> dict:
    """Return binary predictions for each model."""
    return {
        name: int(info["model"].predict(X)[0])
        for name, info in trained.items()
    }

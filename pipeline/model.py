# Pipeline Step 4: XGBoost Model Training & Evaluation
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

_ROOT = pathlib.Path(__file__).parent.parent


def load_best_params(feature_set: str, config: dict) -> dict:
    """Load tuned hyperparameters for a feature set if available, else fall back to config.

    Args:
        feature_set: one of 'physchem', 'esm', 'combined'
        config: the base CONFIG dict (used as fallback)

    Returns:
        A config dict with config["model"] replaced by tuned params if found.
    """
    params_path = _ROOT / f"models/best_params_{feature_set}.json"
    if params_path.exists():
        with open(params_path) as f:
            tuned = json.load(f)
        print(f"Loaded tuned params for '{feature_set}' from {params_path}")
        print(f"  Best CV RMSE: {tuned['best_cv_rmse']:.4f}  ({tuned['n_trials']} trials)")
        merged = dict(config)
        merged["model"] = tuned["params"]
        return merged
    else:
        print(f"No tuned params found for '{feature_set}' — using config defaults")
        print(f"  Run: python scripts/tune_hyperparams.py --feature-set {feature_set}")
        return config


def evaluate_model(y_true, y_pred) -> dict:
    """Return RMSE, MAE, R² for a set of predictions."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def _make_model(config: dict, early_stopping: bool = False) -> XGBRegressor:
    """Build XGBRegressor from config.

    Supports both the minimal config format (model.n_estimators/max_depth/learning_rate)
    and the full tuned-params format produced by scripts/tune_hyperparams.py.
    Any key present in config["model"] is passed through to XGBRegressor.
    """
    model_params = dict(config["model"])
    kwargs = dict(**model_params, random_state=config["seed"], verbosity=0, n_jobs=-1)
    if early_stopping:
        kwargs["early_stopping_rounds"] = 50
    return XGBRegressor(**kwargs)


def train_cv(pairs_df: pd.DataFrame, config: dict) -> list[dict]:
    """Run k-fold cross-validation using the pre-assigned folds.

    Returns a list of per-fold metric dicts (keys: fold, rmse, mae, r2, n).
    """
    feature_cols = config["feature_cols"]
    n_folds = config["n_folds"]
    test_fold = config["test_fold"]

    # XGBoost behandelt fehlende Merkmalswerte nativ (lernt je Split eine Default-Richtung).
    # Daher nur auf Zielgröße und Fold filtern — ein dropna über feature_cols würde Paare
    # verwerfen, die das Modell verarbeiten kann (z. B. 55 Test-Paare ohne AlphaFold-SASA).
    clean = pairs_df.dropna(subset=["delta_log10kcat", "fold"]).copy()
    train_val = clean[clean["fold"] < n_folds]

    cv_results = []
    for val_fold in range(n_folds):
        X_train = train_val[train_val["fold"] != val_fold][feature_cols]
        y_train = train_val[train_val["fold"] != val_fold]["delta_log10kcat"]
        X_val = train_val[train_val["fold"] == val_fold][feature_cols]
        y_val = train_val[train_val["fold"] == val_fold]["delta_log10kcat"]

        model = _make_model(config, early_stopping=True)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        preds = model.predict(X_val)

        metrics = evaluate_model(y_val, preds)
        metrics["fold"] = val_fold
        cv_results.append(metrics)

    return cv_results


def train_final(pairs_df: pd.DataFrame, config: dict) -> tuple:
    """Train on all CV folds, evaluate on the test fold.

    Returns (trained XGBRegressor, test metric dict).
    """
    feature_cols = config["feature_cols"]
    n_folds = config["n_folds"]
    test_fold = config["test_fold"]

    # Siehe train_cv: XGBoost verarbeitet NaN nativ, deshalb kein dropna über feature_cols.
    clean = pairs_df.dropna(subset=["delta_log10kcat", "fold"]).copy()
    train_val = clean[clean["fold"] < n_folds]
    test = clean[clean["fold"] == test_fold]

    model = _make_model(config)
    model.fit(train_val[feature_cols], train_val["delta_log10kcat"])

    test_preds = model.predict(test[feature_cols])
    test_metrics = evaluate_model(test["delta_log10kcat"], test_preds)

    return model, test_metrics


def per_feature_r2(pairs_df: pd.DataFrame, config: dict) -> dict:
    """Fit a univariate LinearRegression per feature on the test fold.

    Returns a dict mapping feature name -> R² on the test set.
    """
    feature_cols = config["feature_cols"]
    n_folds = config["n_folds"]
    test_fold = config["test_fold"]

    # LinearRegression verträgt kein NaN, filtert aber unten je Merkmal einzeln —
    # ein globales dropna über alle feature_cols wäre unnötig streng.
    clean = pairs_df.dropna(subset=["delta_log10kcat", "fold"]).copy()
    train_val = clean[clean["fold"] < n_folds]
    test = clean[clean["fold"] == test_fold]

    result = {}
    for feat in feature_cols:
        # Drop rows with NaN in this specific feature
        tr = train_val[[feat, "delta_log10kcat"]].dropna()
        te = test[[feat, "delta_log10kcat"]].dropna()

        lr = LinearRegression()
        lr.fit(tr[[feat]], tr["delta_log10kcat"])
        preds = lr.predict(te[[feat]])
        result[feat] = float(r2_score(te["delta_log10kcat"], preds))

    return result

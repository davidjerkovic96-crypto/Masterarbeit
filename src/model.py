import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor


def evaluate_model(y_true, y_pred) -> dict:
    """Return RMSE, MAE, R² for a set of predictions."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def _make_model(config: dict) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=config["model"]["n_estimators"],
        max_depth=config["model"]["max_depth"],
        learning_rate=config["model"]["learning_rate"],
        random_state=config["seed"],
        verbosity=0,
    )


def train_cv(pairs_df: pd.DataFrame, config: dict) -> list[dict]:
    """Run k-fold cross-validation using the pre-assigned folds.

    Returns a list of per-fold metric dicts (keys: fold, rmse, mae, r2, n).
    """
    feature_cols = config["feature_cols"]
    n_folds = config["n_folds"]
    test_fold = config["test_fold"]

    clean = pairs_df.dropna(subset=feature_cols + ["delta_log10kcat", "fold"]).copy()
    train_val = clean[clean["fold"] < n_folds]

    cv_results = []
    for val_fold in range(n_folds):
        X_train = train_val[train_val["fold"] != val_fold][feature_cols]
        y_train = train_val[train_val["fold"] != val_fold]["delta_log10kcat"]
        X_val = train_val[train_val["fold"] == val_fold][feature_cols]
        y_val = train_val[train_val["fold"] == val_fold]["delta_log10kcat"]

        model = _make_model(config)
        model.fit(X_train, y_train)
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

    clean = pairs_df.dropna(subset=feature_cols + ["delta_log10kcat", "fold"]).copy()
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

    clean = pairs_df.dropna(subset=feature_cols + ["delta_log10kcat", "fold"]).copy()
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

"""
Hyperparameter tuning for the kcat prediction pipeline using Optuna.

Tunes XGBoost separately for each feature set so each model is fairly compared.

Usage (from E:/Masterarbeit):
    # Tune physicochemical features (always available)
    python scripts/tune_hyperparams.py --feature-set physchem --trials 100

    # Tune ESM features (requires precomputed embeddings + PCA)
    python scripts/tune_hyperparams.py --feature-set esm --trials 100

    # Tune combined features
    python scripts/tune_hyperparams.py --feature-set combined --trials 100

Output:
    models/best_params_{feature_set}.json   -- best hyperparameters
    models/study_{feature_set}.db           -- full Optuna study (resumable)
    reports/figures/tuning_{feature_set}.png        -- optimization history + param importance

Results are also appended to experiments/log.md.
"""

import argparse
import json
import pathlib
import sys
import datetime

import numpy as np
import optuna
import pandas as pd
from xgboost import XGBRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import root_mean_squared_error

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from pipeline.config import CONFIG
from pipeline.data import load_dataset, parse_and_validate_kcat
from pipeline.features.classification import classify_entries
from pipeline.features.numbering import correct_numbering
from pipeline.features.physicochemical import build_pairs, compute_delta_features
from pipeline.features.substitution import add_substitution_features
from pipeline.features.structural import compute_structural_features
from pipeline.splitting import build_within_group_cv_folds

ROOT = pathlib.Path(__file__).parent.parent


# ── feature set builders ─────────────────────────────────────────────────────

def build_physchem(pairs_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (pairs_df, feature_cols) for physicochemical-only features."""
    return pairs_df, CONFIG["feature_cols"]


def build_esm(pairs_df: pd.DataFrame, pca_dims: int = 50) -> tuple[pd.DataFrame, list[str]]:
    """Return (pairs_df, feature_cols) with PCA-reduced ESM features."""
    from pipeline.features.esm import compute_esm_features

    emb_dir = ROOT / "data/esm_embeddings"
    if not emb_dir.exists():
        raise FileNotFoundError(
            f"Embeddings not found at {emb_dir}. Run scripts/precompute_esm.py first."
        )

    print("Loading ESM embeddings ...")
    pairs_df = compute_esm_features(pairs_df, str(emb_dir))

    train_mask = pairs_df["fold"] < CONFIG["test_fold"]
    delta_mean_mat = np.stack(pairs_df["esm_delta_mean"].values)
    delta_tok_mat  = np.stack(pairs_df["esm_delta_tok"].values)

    pca_mean = PCA(n_components=pca_dims, random_state=CONFIG["seed"])
    pca_tok  = PCA(n_components=pca_dims, random_state=CONFIG["seed"])
    pca_mean.fit(delta_mean_mat[train_mask])
    pca_tok.fit(delta_tok_mat[train_mask])

    mean_reduced = pca_mean.transform(delta_mean_mat)
    tok_reduced  = pca_tok.transform(delta_tok_mat)

    mean_cols = [f"esm_mean_pc{i}" for i in range(pca_dims)]
    tok_cols  = [f"esm_tok_pc{i}"  for i in range(pca_dims)]

    esm_df = pd.DataFrame(
        np.hstack([mean_reduced, tok_reduced]),
        index=pairs_df.index,
        columns=mean_cols + tok_cols,
    )
    pairs_df = pd.concat([pairs_df, esm_df], axis=1)
    feature_cols = mean_cols + tok_cols + ["esm_cosine_sim"]

    var_mean = pca_mean.explained_variance_ratio_.cumsum()[pca_dims - 1]
    var_tok  = pca_tok.explained_variance_ratio_.cumsum()[pca_dims - 1]
    print(f"PCA variance explained — delta_mean: {var_mean:.1%}, delta_tok: {var_tok:.1%}")

    return pairs_df, feature_cols


def build_combined(pairs_df: pd.DataFrame, pca_dims: int = 50) -> tuple[pd.DataFrame, list[str]]:
    pairs_df, esm_cols = build_esm(pairs_df, pca_dims)
    return pairs_df, CONFIG["feature_cols"] + esm_cols


FEATURE_SETS = {
    "physchem": build_physchem,
    "esm":      build_esm,
    "combined": build_combined,
}


# ── CV objective ─────────────────────────────────────────────────────────────

def cv_rmse(pairs_df: pd.DataFrame, feature_cols: list[str], params: dict) -> float:
    """Run 5-fold CV and return mean RMSE. Used as the Optuna objective."""
    target = "delta_log10kcat"
    n_folds = CONFIG["n_folds"]
    seed    = CONFIG["seed"]

    clean = pairs_df.dropna(subset=feature_cols + [target, "fold"]).copy()
    cv_data = clean[clean["fold"] < n_folds]

    fold_rmses = []
    for val_fold in range(n_folds):
        X_tr = cv_data[cv_data["fold"] != val_fold][feature_cols]
        y_tr = cv_data[cv_data["fold"] != val_fold][target]
        X_val = cv_data[cv_data["fold"] == val_fold][feature_cols]
        y_val = cv_data[cv_data["fold"] == val_fold][target]

        model = XGBRegressor(
            **params,
            random_state=seed,
            verbosity=0,
            n_jobs=-1,
            device="cuda",        # use the 2070 Super for training too
            tree_method="hist",
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        fold_rmses.append(float(root_mean_squared_error(y_val, model.predict(X_val))))

    return float(np.mean(fold_rmses))


def make_objective(pairs_df: pd.DataFrame, feature_cols: list[str]):
    """Return an Optuna objective function closed over pairs_df and feature_cols."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            # Tree structure
            "n_estimators":     trial.suggest_int("n_estimators", 100, 1000),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            # Learning
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            # Stochastic regularization
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "colsample_bylevel":trial.suggest_float("colsample_bylevel", 0.5, 1.0),
            # Penalty regularization
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 2.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 5.0, log=True),
            # Tree-specific
            "gamma":            trial.suggest_float("gamma", 0.0, 1.0),
        }
        return cv_rmse(pairs_df, feature_cols, params)

    return objective


# ── plotting ─────────────────────────────────────────────────────────────────

def save_plots(study: optuna.Study, feature_set: str) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=(16, 10))
        gs = gridspec.GridSpec(2, 2, figure=fig)

        # 1. Optimization history
        ax1 = fig.add_subplot(gs[0, :])
        values = [t.value for t in study.trials if t.value is not None]
        best_so_far = np.minimum.accumulate(values)
        ax1.plot(values, alpha=0.4, linewidth=0.8, label="Trial RMSE", color="#4C72B0")
        ax1.plot(best_so_far, linewidth=2, label="Best RMSE so far", color="#C44E52")
        ax1.axhline(1.28, color="gray", linestyle="--", linewidth=1, label="Baseline (mean pred)")
        ax1.set_xlabel("Trial")
        ax1.set_ylabel("CV RMSE")
        ax1.set_title(f"Optimization History — {feature_set}")
        ax1.legend()
        ax1.grid(alpha=0.3)

        # 2. Parameter importance
        ax2 = fig.add_subplot(gs[1, 0])
        try:
            importances = optuna.importance.get_param_importances(study)
            params_sorted = sorted(importances.items(), key=lambda x: x[1])
            ax2.barh([p for p, _ in params_sorted], [v for _, v in params_sorted], color="#55A868")
            ax2.set_xlabel("Importance")
            ax2.set_title("Parameter Importance")
            ax2.grid(alpha=0.3, axis="x")
        except Exception:
            ax2.text(0.5, 0.5, "Not enough trials for importance", ha="center", va="center")

        # 3. Best params table
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.axis("off")
        best = study.best_params
        rows = [[k, f"{v:.4g}"] for k, v in sorted(best.items())]
        tbl = ax3.table(
            cellText=rows,
            colLabels=["Parameter", "Best Value"],
            cellLoc="left",
            loc="center",
        )
        tbl.auto_set_font_size(True)
        tbl.scale(1.2, 1.4)
        ax3.set_title(f"Best Params (CV RMSE = {study.best_value:.4f})", pad=20)

        plt.tight_layout()
        out = ROOT / f"reports/figures/tuning_{feature_set}.png"
        out.parent.mkdir(exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved plot to {out}")

    except Exception as e:
        print(f"Could not save plots: {e}")


# ── logging ───────────────────────────────────────────────────────────────────

def append_to_log(feature_set: str, study: optuna.Study, n_trials: int) -> None:
    log_path = ROOT / "experiments/log.md"
    log_path.parent.mkdir(exist_ok=True)

    header = """# Experiment Log — kcat Prediction (Master Thesis)

Tracks all model runs, feature experiments, and hypothesis tests for predicting Δlog₁₀(kcat) from point mutations.

**Baselines (for reference)**:
- Always predict 0: RMSE = 1.56
- Always predict mean: RMSE = 1.28

---
"""
    if not log_path.exists():
        log_path.write_text(header, encoding='utf-8')

    today = datetime.date.today().isoformat()
    best = study.best_params
    best_rmse = study.best_value
    improvement = (1.28 - best_rmse) / 1.28 * 100

    lines = [
        f"\n## Hyperparameter Tuning — {feature_set} · {today}\n\n",
        f"**Trials**: {n_trials}  |  "
        f"**Best CV RMSE**: {best_rmse:.4f}  |  "
        f"**vs baseline**: {improvement:+.1f}%\n\n",
        "### Best Parameters\n",
        "| Parameter | Value |\n",
        "|-----------|-------|\n",
    ]
    for k, v in sorted(best.items()):
        lines.append(f"| `{k}` | {v:.6g} |\n")

    lines.append(f"\n**Study DB**: `models/study_{feature_set}.db` (resumable with `--resume`)\n")
    lines.append(f"**Plot**: `reports/figures/tuning_{feature_set}.png`\n")
    lines.append("\n### Observations\n- _Fill in after reviewing_\n")
    lines.append("\n---\n")

    with open(log_path, "a", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Logged to {log_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Tune XGBoost hyperparameters with Optuna")
    parser.add_argument(
        "--feature-set",
        choices=list(FEATURE_SETS.keys()),
        required=True,
        help="Which feature set to tune for",
    )
    parser.add_argument(
        "--trials", type=int, default=100,
        help="Number of Optuna trials (default: 100)",
    )
    parser.add_argument(
        "--pca-dims", type=int, default=50,
        help="PCA dimensions for ESM features (default: 50)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume an existing study from the .db file instead of starting fresh",
    )
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="Parallel Optuna workers (default: 1; >1 requires care with GPU)",
    )
    args = parser.parse_args()

    # ── 1. Build dataset ──────────────────────────────────────────────────────
    print("Loading and preprocessing dataset ...")
    df = load_dataset(str(ROOT / "data/df_kcat_final.pkl"))
    df = parse_and_validate_kcat(df)
    df = classify_entries(df)
    if CONFIG.get("correct_numbering"):
        df = correct_numbering(df)
    pairs_df = build_pairs(df, include_mut_mut=CONFIG["include_mut_mut"])
    pairs_df = compute_delta_features(pairs_df)
    pairs_df = add_substitution_features(pairs_df)
    pairs_df = build_within_group_cv_folds(pairs_df, CONFIG)
    pairs_df = compute_structural_features(pairs_df)
    print(f"Dataset ready: {pairs_df.shape[0]} pairs")

    # ── 2. Build feature set ──────────────────────────────────────────────────
    print(f"Building feature set: {args.feature_set} ...")
    builder = FEATURE_SETS[args.feature_set]
    if args.feature_set == "physchem":
        pairs_df, feature_cols = builder(pairs_df)
    else:
        pairs_df, feature_cols = builder(pairs_df, pca_dims=args.pca_dims)
    print(f"Feature set ready: {len(feature_cols)} features")

    # ── 3. Set up Optuna study ────────────────────────────────────────────────
    db_path = ROOT / f"models/study_{args.feature_set}.db"
    db_path.parent.mkdir(exist_ok=True)
    storage = f"sqlite:///{db_path}"
    study_name = f"kcat_{args.feature_set}"

    if args.resume:
        study = optuna.load_study(study_name=study_name, storage=storage)
        existing = len(study.trials)
        print(f"Resuming study '{study_name}' with {existing} existing trials")
    else:
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=CONFIG["seed"]),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
            load_if_exists=True,
        )
        existing = len(study.trials)
        if existing > 0:
            print(f"Study already exists with {existing} trials — continuing (use --resume to be explicit)")

    # ── 4. Run optimization ───────────────────────────────────────────────────
    objective = make_objective(pairs_df, feature_cols)

    print(f"\nRunning {args.trials} trials for '{args.feature_set}' ...")
    print(f"Study: {study_name}  |  Storage: {db_path}")
    print(f"Baseline CV RMSE to beat: ~1.165 (physchem) / 1.28 (mean)\n")

    total_trials = existing + args.trials

    def progress_callback(study: optuna.Study, trial: optuna.Trial) -> None:
        n = len(study.trials)
        if n % 10 == 0 or n == 1:
            val = trial.value if trial.value is not None else float("nan")
            print(
                f"  Trial {n:>4}/{total_trials}  "
                f"RMSE={val:.4f}  "
                f"Best={study.best_value:.4f}  "
                f"lr={trial.params.get('learning_rate', 0):.4f}  "
                f"depth={trial.params.get('max_depth', '?')}  "
                f"n_est={trial.params.get('n_estimators', '?')}"
            )

    study.optimize(
        objective,
        n_trials=args.trials,
        n_jobs=args.jobs,
        callbacks=[progress_callback],
        show_progress_bar=False,
    )

    # ── 5. Save best params ───────────────────────────────────────────────────
    best_params = study.best_params
    best_rmse   = study.best_value

    out_path = ROOT / f"models/best_params_{args.feature_set}.json"
    payload = {
        "feature_set": args.feature_set,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "best_cv_rmse": best_rmse,
        "n_trials": len(study.trials),
        "tuned_at": datetime.datetime.now().isoformat(),
        "params": best_params,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    # ── 6. Print summary ──────────────────────────────────────────────────────
    improvement = (1.28 - best_rmse) / 1.28 * 100
    print(f"\n{'='*60}")
    print(f"Feature set : {args.feature_set}  ({len(feature_cols)} features)")
    print(f"Trials      : {len(study.trials)}")
    print(f"Best CV RMSE: {best_rmse:.4f}  ({improvement:+.1f}% vs mean baseline)")
    print(f"\nBest parameters:")
    for k, v in sorted(best_params.items()):
        print(f"  {k:22s}: {v:.6g}")
    print(f"\nSaved to: {out_path}")
    print(f"{'='*60}")

    # ── 7. Plots + log ────────────────────────────────────────────────────────
    save_plots(study, args.feature_set)
    append_to_log(args.feature_set, study, len(study.trials))


if __name__ == "__main__":
    main()

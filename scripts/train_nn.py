"""
train_nn.py — Train MLP on physchem features and save results as a run JSON.

Usage:
    python scripts/train_nn.py
    python scripts/train_nn.py --feature-set physchem
    python scripts/train_nn.py --hidden-dims 128 64 32  # default
    python scripts/train_nn.py --hidden-dims 256 128 64 32  # deeper
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import CONFIG
from pipeline.data import load_dataset, parse_and_validate_kcat
from pipeline.features.classification import classify_entries
from pipeline.features.numbering import correct_numbering
from pipeline.features.physicochemical import build_pairs, compute_delta_features
from pipeline.features.substitution import add_substitution_features
from pipeline.splitting import build_protein_level_cv_folds
from pipeline.nn_model import train_cv_mlp, train_final_mlp
from scripts.generate_report import save_run_json, generate_html_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-dims", type=int, nargs="+",
                        default=[128, 64, 32],
                        help="Hidden layer sizes (default: 128 64 32)")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── 1. Build dataset ──────────────────────────────────────────────────────
    print("Loading dataset ...")
    df = load_dataset(str(ROOT / "data/df_kcat_final.pkl"))
    df = parse_and_validate_kcat(df)
    df = classify_entries(df)
    if CONFIG.get("correct_numbering"):
        df = correct_numbering(df)
    pairs_df = build_pairs(df, include_mut_mut=CONFIG["include_mut_mut"])
    pairs_df = compute_delta_features(pairs_df)
    pairs_df = add_substitution_features(pairs_df)
    pairs_df = build_protein_level_cv_folds(pairs_df, CONFIG)
    print(f"Dataset ready: {pairs_df.shape[0]} pairs")

    # ── 2. Build config ───────────────────────────────────────────────────────
    hidden_dims = tuple(args.hidden_dims)
    arch_str = "-".join(str(h) for h in hidden_dims)
    run_name = f"mlp_physchem_{arch_str}"

    config = dict(CONFIG)
    config["run_name"] = run_name
    config["model"] = {
        "type": "MLP",
        "hidden_dims": list(hidden_dims),
        "dropout": args.dropout,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
    }
    config["nn"] = config["model"]

    print(f"\nArchitecture: Input({len(config['feature_cols'])}) -> "
          + " -> ".join(f"Linear({h})+BN+ReLU+Drop" for h in hidden_dims)
          + " -> Linear(1)")
    print(f"Run name: {run_name}\n")

    # ── 3. CV ─────────────────────────────────────────────────────────────────
    print("Running 5-fold CV ...")
    cv_results = train_cv_mlp(pairs_df, config, device=device)

    cv_rmse = np.mean([r["rmse"] for r in cv_results])
    cv_r2   = np.mean([r["r2"]   for r in cv_results])
    print(f"\nCV mean: RMSE={cv_rmse:.4f}  R²={cv_r2:.4f}")

    # ── 4. Final model ────────────────────────────────────────────────────────
    print("\nTraining final model ...")
    _, _, test_metrics = train_final_mlp(pairs_df, config, device=device)
    print(f"Test: RMSE={test_metrics['rmse']:.4f}  "
          f"MAE={test_metrics['mae']:.4f}  "
          f"R²={test_metrics['r2']:.4f}  "
          f"n={test_metrics['n']}")

    # ── 5. Save ───────────────────────────────────────────────────────────────
    # Dummy model object for save_run_json (no feature importances for MLP)
    class _DummyModel:
        pass

    save_run_json(config, cv_results, test_metrics, _DummyModel(), per_feat_r2={})
    generate_html_report()


if __name__ == "__main__":
    main()

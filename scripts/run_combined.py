"""
run_combined.py — Combined-Modell (Physchem + ESM-2) einmal trainieren und protokollieren.

Nutzt die Hyperparameter aus models/best_params_combined.json und schreibt ein
Run-JSON nach experiments/runs/. Ob die Nummerierungs-Korrektur aktiv ist, steuert
CONFIG["correct_numbering"] (pipeline/config.py).

Usage:
    conda run -n AI python scripts/run_combined.py [--run-name <name>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import CONFIG  # noqa: E402
from pipeline.data import load_dataset, parse_and_validate_kcat  # noqa: E402
from pipeline.features.classification import classify_entries  # noqa: E402
from pipeline.features.numbering import correct_numbering  # noqa: E402
from pipeline.features.physicochemical import build_pairs, compute_delta_features  # noqa: E402
from pipeline.features.structural import compute_structural_features  # noqa: E402
from pipeline.features.substitution import add_substitution_features  # noqa: E402
from pipeline.model import per_feature_r2, train_cv, train_final  # noqa: E402
from pipeline.splitting import build_protein_level_cv_folds  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from generate_report import save_run_json  # noqa: E402
from tune_hyperparams import build_combined  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="combined_numbering_fixed")
    ap.add_argument("--pca-dims", type=int, default=50)
    ap.add_argument("--no-numbering-fix", action="store_true",
                    help="Nummerierungs-Korrektur erzwungen aus (überschreibt CONFIG)")
    ap.add_argument("--params", default=None,
                    help="Alternative best_params-JSON (Default: models/best_params_combined.json)")
    ap.add_argument("--no-save", action="store_true", help="Kein Run-JSON schreiben (Kontrollläufe)")
    args = ap.parse_args()

    fixed = bool(CONFIG.get("correct_numbering")) and not args.no_numbering_fix
    print(f"Nummerierungs-Korrektur: {'aktiv' if fixed else 'inaktiv'}")

    df = load_dataset(ROOT / "data" / "df_kcat_final.pkl")
    df = parse_and_validate_kcat(df)
    df = classify_entries(df)
    if fixed:
        df = correct_numbering(df)

    pairs = build_pairs(df, include_mut_mut=CONFIG["include_mut_mut"])
    pairs = compute_delta_features(pairs)
    pairs = add_substitution_features(pairs)
    pairs = build_protein_level_cv_folds(pairs, CONFIG)
    pairs = compute_structural_features(pairs)
    pairs, feature_cols = build_combined(pairs, pca_dims=args.pca_dims)
    print(f"Paare: {len(pairs)} | Merkmale: {len(feature_cols)}")

    params_path = Path(args.params) if args.params else ROOT / "models" / "best_params_combined.json"
    raw = json.loads(params_path.read_text())
    # Die Tuning-Dateien legen die Hyperparameter unter "params" ab; der Rest ist Metadaten.
    params = raw["params"] if "params" in raw else raw
    print(f"Hyperparameter: {params_path.name} "
          f"({len(params)} Werte, best_cv_rmse={raw.get('best_cv_rmse', '?')})")
    if not params:
        raise SystemExit(f"Keine Hyperparameter in {params_path} gefunden.")

    cfg = dict(CONFIG)
    cfg.update({"feature_cols": feature_cols, "model": params, "run_name": args.run_name})

    cv = train_cv(pairs, cfg)
    model, test = train_final(pairs, cfg)

    # Baseline: konstanter Trainings-Mittelwert auf dem Test-Fold
    tr = pairs[pairs["fold"] < cfg["n_folds"]]
    te = pairs[pairs["fold"] == cfg["test_fold"]]
    mu = float(tr["delta_log10kcat"].mean())
    base = float(np.sqrt(np.mean((te["delta_log10kcat"].to_numpy() - mu) ** 2)))

    cv_rmse = float(np.mean([f["rmse"] for f in cv]))
    cv_std = float(np.std([f["rmse"] for f in cv]))
    esm_share = sum(v for f, v in zip(feature_cols, model.feature_importances_)
                    if f.startswith("esm") or f == "cosine_sim") / float(model.feature_importances_.sum())

    print(f"\nCV RMSE   : {cv_rmse:.4f} ± {cv_std:.4f}")
    print(f"Test RMSE : {test['rmse']:.4f}   (Baseline {base:.4f})")
    print(f"Test R²   : {test['r2']:.4f}")
    print(f"ESM-Anteil an der Feature-Importance: {esm_share*100:.1f} %")

    if args.no_save:
        print("\n(Kontrolllauf — kein Run-JSON geschrieben)")
    else:
        path = save_run_json(cfg, cv, test, model, per_feature_r2(pairs, cfg))
        print(f"\nRun-JSON: {path}")


if __name__ == "__main__":
    main()

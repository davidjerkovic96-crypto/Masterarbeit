"""
eval_numbering_fix.py — Wirkt sich die Nummerierungs-Korrektur auf die Güte aus?

Vergleicht auf identischem protein-level Split drei Varianten:
  A  Baseline           — unverändert (Stand der bisherigen Runs)
  B  Mismatch entfernt  — Paare mit nicht passender Annotation ausgeschlossen
  C  Offset korrigiert  — Positionen je Protein korrigiert (pipeline/features/numbering.py)
  D  C + Rest entfernt  — korrigiert und verbleibende Mismatches ausgeschlossen

Nur Physchem-Merkmale (7), damit der Lauf ohne ESM-Embeddings auskommt.
Der Split hängt allein an den UniprotIDs und ist daher in allen Varianten identisch.

Usage:
    conda run -n AI python scripts/eval_numbering_fix.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import CONFIG  # noqa: E402
from pipeline.data import load_dataset, parse_and_validate_kcat  # noqa: E402
from pipeline.features.classification import classify_entries  # noqa: E402
from pipeline.features.numbering import (  # noqa: E402
    correct_numbering, site_matches_sequence,
)
from pipeline.features.physicochemical import build_pairs, compute_delta_features  # noqa: E402
from pipeline.features.structural import compute_structural_features  # noqa: E402
from pipeline.features.substitution import add_substitution_features  # noqa: E402
from pipeline.splitting import build_protein_level_cv_folds  # noqa: E402

TARGET = "delta_log10kcat"
FEATS = CONFIG["feature_cols"]
N_FOLDS, TEST_FOLD = CONFIG["n_folds"], CONFIG["test_fold"]
OUT = ROOT / "reports" / "numbering_fix.json"
PARAMS_FILE = ROOT / "models" / "best_params_physchem.json"


def _pair_site_ok(row):
    a = site_matches_sequence(row["wt_sequence"], row["position"], row["wt_aa"])
    if row["pair_type"] == "wt_mut":
        return a
    b = site_matches_sequence(row["wt_sequence"], row["b_position"], row["b_wt_aa"])
    return None if a is None or b is None else bool(a and b)


def build(df):
    pairs = build_pairs(df, include_mut_mut=CONFIG["include_mut_mut"])
    pairs = compute_delta_features(pairs)
    pairs = add_substitution_features(pairs)
    pairs = compute_structural_features(pairs)
    pairs = build_protein_level_cv_folds(pairs, CONFIG)
    pairs["site_ok"] = pairs.apply(_pair_site_ok, axis=1)
    return pairs.dropna(subset=[TARGET, "fold"]).copy()


def evaluate(pairs, params, label):
    from xgboost import XGBRegressor
    from sklearn.metrics import mean_squared_error, r2_score

    tr_all = pairs[pairs["fold"] < N_FOLDS]
    te = pairs[pairs["fold"] == TEST_FOLD]

    cv = []
    for f in range(N_FOLDS):
        tr, va = tr_all[tr_all["fold"] != f], tr_all[tr_all["fold"] == f]
        mdl = XGBRegressor(**params)
        mdl.fit(tr[FEATS], tr[TARGET])
        cv.append(float(np.sqrt(mean_squared_error(va[TARGET], mdl.predict(va[FEATS])))))

    mdl = XGBRegressor(**params)
    mdl.fit(tr_all[FEATS], tr_all[TARGET])
    pred = mdl.predict(te[FEATS])
    rmse = float(np.sqrt(mean_squared_error(te[TARGET], pred)))
    r2 = float(r2_score(te[TARGET], pred))

    # Baseline: konstanter Trainings-Mittelwert auf diesem Test-Set
    mu = float(tr_all[TARGET].mean())
    base = float(np.sqrt(np.mean((te[TARGET].to_numpy() - mu) ** 2)))

    # Zusätzlich: nur auf WT→Mut-Paaren des Test-Sets
    wm = te[te["pair_type"] == "wt_mut"]
    r2_wm = float(r2_score(wm[TARGET], mdl.predict(wm[FEATS]))) if len(wm) else None

    res = {
        "label": label,
        "n_train": int(len(tr_all)), "n_test": int(len(te)),
        "cv_rmse": round(float(np.mean(cv)), 4), "cv_std": round(float(np.std(cv)), 4),
        "test_rmse": round(rmse, 4), "test_r2": round(r2, 4),
        "baseline_rmse": round(base, 4),
        "test_r2_wt_mut": None if r2_wm is None else round(r2_wm, 4),
        "n_test_wt_mut": int(len(wm)),
    }
    print(f"  {label:26s} train={res['n_train']:6d} test={res['n_test']:5d} | "
          f"CV {res['cv_rmse']:.4f}±{res['cv_std']:.4f} | "
          f"Test RMSE {res['test_rmse']:.4f} R² {res['test_r2']:+.4f} | "
          f"nur WT→Mut R² {res['test_r2_wt_mut']:+.4f}")
    return res


def main():
    raw = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
    # Die Tuning-Dateien legen die Hyperparameter unter "params" ab; der Rest ist Metadaten.
    params = dict(raw["params"]) if "params" in raw else dict(raw)
    params.setdefault("random_state", CONFIG["seed"])
    params.setdefault("n_jobs", -1)
    print(f"Hyperparameter: {PARAMS_FILE.name} ({len(params)} Werte, "
          f"getunt für {raw.get('n_features', '?')} Merkmale)")

    df = classify_entries(parse_and_validate_kcat(load_dataset(ROOT / "data" / "df_kcat_final.pkl")))

    print("Baseline (ohne Korrektur):")
    base_pairs = build(df)
    n_bad_base = int((base_pairs["site_ok"] != True).sum())
    print(f"  Mismatch-Paare: {n_bad_base} von {len(base_pairs)} "
          f"({n_bad_base/len(base_pairs)*100:.1f} %)")

    print("\nNummerierungs-Korrektur:")
    df_fix = correct_numbering(df)
    fix_pairs = build(df_fix)
    n_bad_fix = int((fix_pairs["site_ok"] != True).sum())
    print(f"  Mismatch-Paare: {n_bad_fix} von {len(fix_pairs)} "
          f"({n_bad_fix/len(fix_pairs)*100:.1f} %)  —  repariert: {n_bad_base - n_bad_fix}")

    print("\nErgebnisse (Physchem 7, identischer Split):")
    results = [
        evaluate(base_pairs, params, "A Baseline"),
        evaluate(base_pairs[base_pairs.site_ok == True], params, "B Mismatch entfernt"),
        evaluate(fix_pairs, params, "C Offset korrigiert"),
        evaluate(fix_pairs[fix_pairs.site_ok == True], params, "D C + Rest entfernt"),
    ]

    OUT.write_text(json.dumps({
        "params": params,
        "mismatch_before": n_bad_base, "mismatch_after": n_bad_fix,
        "n_pairs": int(len(base_pairs)),
        "results": results,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nGeschrieben: {OUT}")
    print("\nHinweis: Test-Sets der Varianten B und D sind kleiner, die Test-RMSE")
    print("daher nicht direkt mit A/C vergleichbar. Aussagekräftig ist Variante C.")


if __name__ == "__main__":
    main()

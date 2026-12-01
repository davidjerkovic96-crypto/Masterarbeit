"""
additivity_baseline.py — Der Massstab fuer die Mehrfachmutations-Kodierungen.

Idee: Wirken Mutationen unabhaengig, addieren sich ihre Effekte im Log. Die Baseline
trainiert daher NUR auf Einzelmutations-Paaren und sagt eine Mehrfachmutante als
SUMME der Einzelvorhersagen voraus:

    pred(A -> B) = sum over (B\\A) pred(WT -> mut) - sum over (A\\B) pred(WT -> mut)

Schlaegt eine Mengen-Kodierung diese Zahl nicht, verdient sie ihren Platz nicht.

ESM bleibt aussen vor: die Einzelvorhersage braeuchte ein Embedding der jeweiligen
Einzelmutanten-Sequenz, das fuer die Bestandteile einer Mehrfachmutante meist nicht
existiert. Deshalb laeuft die Baseline auf den Kodierungs-Merkmalen ohne ESM -- und
muss gegen einen `--no-esm`-Lauf von run_multimut.py verglichen werden, damit der
Vergleich derselbe Merkmalsraum ist.

Usage:
    conda run -n AI python -X utf8 scripts/additivity_baseline.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pipeline.config import CONFIG  # noqa: E402
from pipeline.data import load_dataset, parse_and_validate_kcat  # noqa: E402
from pipeline.features.classification import classify_entries  # noqa: E402
from pipeline.features.multimut import build_pairs_multi, encode_stats, MAX_K  # noqa: E402
from pipeline.model import evaluate_model, _make_model  # noqa: E402
from run_multimut import assign_folds_reference, build_encoding  # noqa: E402


def main():
    print("=== Additivitaets-Baseline ===")

    df = parse_and_validate_kcat(load_dataset(ROOT / "data" / "df_kcat_final.pkl"))
    df = classify_entries(df)

    pairs = build_pairs_multi(
        df, max_k=MAX_K, include_mut_mut=CONFIG["include_mut_mut"],
        correct_numbering=bool(CONFIG.get("correct_numbering")),
    )
    pairs, _ = assign_folds_reference(pairs, df, CONFIG)
    pairs, feature_cols = build_encoding(pairs, "stats", with_geometry=False)

    einzel = (pairs["n_mut_a"] <= 1) & (pairs["n_mut_b"] <= 1)
    train = pairs[einzel & (pairs["fold"] < CONFIG["n_folds"])].dropna(
        subset=["delta_log10kcat"])
    print(f"Training nur auf Einzelmutations-Paaren: {len(train)}")

    params_path = ROOT / "models" / "best_params_combined.json"
    raw = json.loads(params_path.read_text())
    params = raw["params"] if "params" in raw else raw
    cfg = dict(CONFIG)
    cfg.update({"feature_cols": feature_cols, "model": params})

    model = _make_model(cfg)
    model.fit(train[feature_cols], train["delta_log10kcat"])

    # Vorhersage der Mehrfachmutanten als Summe der Einzeleffekte
    test = pairs[(pairs["fold"] == CONFIG["test_fold"])
                 & ((pairs["n_mut_a"] > 1) | (pairs["n_mut_b"] > 1))].dropna(
        subset=["delta_log10kcat"])
    print(f"Test-Paare mit k>=2: {len(test)}")

    einzel_cache = {}

    def single_pred(mut, seq, uid):
        key = (uid, mut)
        if key not in einzel_cache:
            vec = encode_stats([], [mut], seq, uid)
            x = pd.DataFrame([vec])[feature_cols]
            einzel_cache[key] = float(model.predict(x)[0])
        return einzel_cache[key]

    preds = []
    for _, r in test.iterrows():
        sa, sb = set(r["muts_a"]), set(r["muts_b"])
        seq, uid = r["wt_sequence"], r["UniprotID"]
        p = sum(single_pred(m, seq, uid) for m in (sb - sa))
        p -= sum(single_pred(m, seq, uid) for m in (sa - sb))
        preds.append(p)

    preds = np.asarray(preds)
    y = test["delta_log10kcat"].to_numpy()

    result = {
        "beschreibung": "Summe der Einzelmutations-Vorhersagen, ohne ESM",
        "n_train_einzelpaare": int(len(train)),
        "k2plus": {**evaluate_model(y, preds), "n": int(len(test))},
    }

    multi_nt = test["nesting_type"].to_numpy()
    for nt in ["nested", "overlap", "disjoint"]:
        m = multi_nt == nt
        if m.sum() > 1:
            result[f"k2plus_{nt}"] = {**evaluate_model(y[m], preds[m]), "n": int(m.sum())}

    for pt in ["wt_mut", "mut_mut"]:
        m = (test["pair_type"] == pt).to_numpy()
        if m.sum() > 1:
            result[f"k2plus_{pt}"] = {**evaluate_model(y[m], preds[m]), "n": int(m.sum())}

    print("\nErgebnis:")
    for key, m in result.items():
        if isinstance(m, dict):
            print(f"  {key:22s} n={m['n']:6d}  RMSE {m['rmse']:.4f}  R2 {m['r2']:+.4f}")

    runs = ROOT / "experiments" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y-%m-%dT%H-%M-%S")
    path = runs / f"{stamp}_additivity_baseline.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nRun-JSON: {path}")


if __name__ == "__main__":
    main()

"""
run_multimut.py — Mehrfachmutations-Modell (k = 1..4) trainieren und protokollieren.

Entwurf: docs/plans/2026-12-01-multimut-vektor.md

Usage:
    conda run -n AI python -X utf8 scripts/run_multimut.py --encoding stats [--geometry]
    conda run -n AI python -X utf8 scripts/run_multimut.py --encoding slots --geometry
    conda run -n AI python -X utf8 scripts/run_multimut.py --encoding stats --max-k 1   # Kontrolle
    conda run -n AI python -X utf8 scripts/run_multimut.py --encoding stats --no-esm

Die Fold-Zuordnung wird aus der bestehenden Einzelmutations-Pipeline UEBERNOMMEN, nicht
neu gezogen -- siehe assign_folds_reference().
"""
import argparse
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
from pipeline.features.physicochemical import build_pairs  # noqa: E402
from pipeline.features.multimut import (  # noqa: E402
    build_pairs_multi, encode_slots, encode_stats, geometry_features,
    SITE_FEATURE_NAMES, GEO_FEATURE_NAMES, MAX_K,
)
from pipeline.model import train_cv, train_final, evaluate_model  # noqa: E402
from pipeline.splitting import build_protein_level_cv_folds  # noqa: E402

ENCODERS = {"slots": encode_slots, "stats": encode_stats}


# ----------------------------------------------------------------- Fold-Zuordnung

def assign_folds_reference(pairs_multi: pd.DataFrame, df: pd.DataFrame, cfg: dict):
    """Folds aus der bestehenden Einzelmutations-Pipeline uebernehmen.

    build_protein_level_cv_folds verteilt die Folds ueber rng.permutation() der
    unique UniprotIDs -- die Zuordnung haengt also an Anzahl UND Reihenfolge der
    Proteine im DataFrame. Mit zusaetzlichen Paaren aendert sich beides, und damit
    jede Fold-Zuordnung. Der Vergleich mit dem protokollierten Test-R² 0,1614 waere
    dann wertlos, weil ein anderer Test-Fold gemessen wird.

    Deshalb: Folds einmal auf den ALTEN Paaren bestimmen und je UniprotID
    uebernehmen. Proteine, die erst durch die Mehrfachmutanten hinzukommen, werden
    anschliessend deterministisch verteilt, ohne die bestehenden zu verschieben.
    """
    alt = build_pairs(df, include_mut_mut=cfg["include_mut_mut"])
    alt = build_protein_level_cv_folds(alt, cfg)
    mapping = alt.drop_duplicates("UniprotID").set_index("UniprotID")["fold"].to_dict()

    neu = sorted(set(pairs_multi["UniprotID"]) - set(mapping))
    for i, uid in enumerate(neu):
        mapping[uid] = i % (cfg["n_folds"] + 1)

    pairs_multi = pairs_multi.copy()
    pairs_multi["fold"] = pairs_multi["UniprotID"].map(mapping).astype(int)
    return pairs_multi, len(neu)


# ------------------------------------------------------------------- Merkmalsbau

def build_encoding(pairs: pd.DataFrame, encoding: str, with_geometry: bool):
    """Kodierung je Zeile berechnen; gibt (pairs_df, feature_cols) zurueck."""
    encoder = ENCODERS[encoding]
    rows = []
    for _, r in pairs.iterrows():
        feats = encoder(r["muts_a"], r["muts_b"], r["wt_sequence"], r["UniprotID"])
        if with_geometry:
            feats.update(geometry_features(r["muts_a"], r["UniprotID"], prefix="a_"))
            feats.update(geometry_features(r["muts_b"], r["UniprotID"], prefix="b_"))
        rows.append(feats)

    feat_df = pd.DataFrame(rows, index=pairs.index)
    # n_mut_a / n_mut_b entstehen in build_pairs_multi UND im Encoder. Ohne diesen
    # Schritt haette der Frame doppelte Spaltennamen, und XGBoost bekaeme fuer die
    # Spalte ein DataFrame statt einer Series.
    doppelt = [c for c in feat_df.columns if c in pairs.columns]
    out = pd.concat([pairs.drop(columns=doppelt), feat_df], axis=1)
    return out, list(feat_df.columns)


def build_esm_multi(pairs: pd.DataFrame, pca_dims: int, strict: bool):
    """ESM-Merkmale fuer Mutationsmengen, PCA auf den Trainings-Folds gefittet."""
    from sklearn.decomposition import PCA
    from pipeline.features.esm import compute_esm_features_multi

    emb_dir = ROOT / "data" / "esm_embeddings"
    print("ESM-Embeddings laden ...")
    pairs = compute_esm_features_multi(pairs, str(emb_dir), strict=strict)

    train_mask = (pairs["fold"] < CONFIG["test_fold"]).to_numpy()
    cols = []
    for src, tag in (("esm_delta_mean", "mean"), ("esm_delta_tok", "tok")):
        mat = np.stack(pairs[src].values)
        pca = PCA(n_components=pca_dims, random_state=CONFIG["seed"])
        pca.fit(mat[train_mask])
        red = pca.transform(mat)
        names = [f"esm_{tag}_pc{i}" for i in range(pca_dims)]
        pairs = pd.concat(
            [pairs, pd.DataFrame(red, index=pairs.index, columns=names)], axis=1
        )
        cols += names
        print(f"  {src}: PCA-{pca_dims}, erklaerte Varianz "
              f"{pca.explained_variance_ratio_.sum()*100:.1f} %")

    pairs = pairs.drop(columns=["esm_delta_mean", "esm_delta_tok"])
    return pairs, cols + ["esm_cosine_sim"]


# -------------------------------------------------------------------- Auswertung

def evaluate_subsets(pairs: pd.DataFrame, model, feature_cols: list, cfg: dict) -> dict:
    """Test-Metriken gesamt, nach k und nach nesting_type.

    Die Gesamtzahl wird von den Einzelmutanten dominiert; ein Gewinn bei den
    Mehrfachmutanten waere darin unsichtbar (Spec, Abschnitt Auswertung).
    """
    test = pairs[pairs["fold"] == cfg["test_fold"]].dropna(subset=["delta_log10kcat"])
    preds = model.predict(test[feature_cols])
    y = test["delta_log10kcat"].to_numpy()

    multi = (test["n_mut_a"] > 1) | (test["n_mut_b"] > 1)
    out = {
        "gesamt": {**evaluate_model(y, preds), "n": int(len(test))},
        "k1": {**evaluate_model(y[~multi], preds[~multi]), "n": int((~multi).sum())},
    }
    if multi.sum() > 1:
        out["k2plus"] = {**evaluate_model(y[multi], preds[multi]), "n": int(multi.sum())}

    for nt in ["nested", "overlap", "disjoint"]:
        m = (test["nesting_type"] == nt).to_numpy() & multi.to_numpy()
        if m.sum() > 1:
            out[f"k2plus_{nt}"] = {**evaluate_model(y[m], preds[m]), "n": int(m.sum())}

    for pt in ["wt_mut", "mut_mut"]:
        m = (test["pair_type"] == pt).to_numpy() & multi.to_numpy()
        if m.sum() > 1:
            out[f"k2plus_{pt}"] = {**evaluate_model(y[m], preds[m]), "n": int(m.sum())}
        # Auch bei k=1 nach Paar-Typ trennen: nur auf den WT->Mutant-Paaren ist die
        # Kodierung mit der Referenz-Pipeline wertgleich (dort ist die A-Seite leer).
        # Fuer mut->mut mischt die Referenz die Konventionen -- sasa_at_pos nimmt sie
        # absolut an A's Position, rel_position als |relB - relA|, waehrend hier
        # durchgaengig B - A gilt. Nur die wt_mut-Teilmenge ist also vergleichbar.
        m1 = (test["pair_type"] == pt).to_numpy() & (~multi).to_numpy()
        if m1.sum() > 1:
            out[f"k1_{pt}"] = {**evaluate_model(y[m1], preds[m1]), "n": int(m1.sum())}

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoding", choices=list(ENCODERS), required=True)
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--no-esm", action="store_true",
                    help="Nur Kodierungs-Merkmale (fuer den Vergleich mit der Baseline)")
    ap.add_argument("--max-k", type=int, default=MAX_K)
    ap.add_argument("--pca-dims", type=int, default=50)
    ap.add_argument("--params", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--reference-features", action="store_true",
                    help="Nur die 7 getunten Merkmale des Referenzlaufs (Kontrolllauf)")
    ap.add_argument("--allow-missing-esm", action="store_true",
                    help="Fehlende Embeddings mit Nullen fuellen statt abzubrechen (NICHT nutzen)")
    args = ap.parse_args()

    name = args.run_name or (
        f"multimut_{args.encoding}"
        + ("_geo" if args.geometry else "")
        + ("_noesm" if args.no_esm else "")
        + (f"_k{args.max_k}" if args.max_k != MAX_K else "")
    )
    print(f"=== Lauf: {name} ===")
    print(f"Kodierung {args.encoding} | Geometrie {args.geometry} | "
          f"ESM {not args.no_esm} | max_k {args.max_k}")

    df = parse_and_validate_kcat(load_dataset(ROOT / "data" / "df_kcat_final.pkl"))
    df = classify_entries(df)

    pairs = build_pairs_multi(
        df, max_k=args.max_k, include_mut_mut=CONFIG["include_mut_mut"],
        correct_numbering=bool(CONFIG.get("correct_numbering")),
    )

    pairs, n_neu = assign_folds_reference(pairs, df, CONFIG)
    print(f"  Folds aus der Referenz-Pipeline uebernommen "
          f"({n_neu} Proteine neu zugeordnet)")

    pairs, feature_cols = build_encoding(pairs, args.encoding, args.geometry)
    print(f"  Kodierungs-Merkmale: {len(feature_cols)}")

    if args.reference_features:
        # Kontrolllauf: nur die 7 getunten Merkmale des Referenzlaufs, als `_sum`.
        # Bei k=1 und leerer A-Seite ist <feat>_sum identisch zum Originalwert, der
        # Merkmalsraum also derselbe wie in CONFIG["feature_cols"]. Ohne n_mut-Spalten,
        # die dem Modell sonst den Paar-Typ verraten -- Information, die der
        # Referenzlauf nicht hatte.
        feature_cols = [f"{f}_sum" for f in CONFIG["feature_cols"]]
        fehlt = [f for f in feature_cols if f not in pairs.columns]
        if fehlt:
            raise SystemExit(f"Referenz-Merkmale fehlen: {fehlt}")
        print(f"  -> auf Referenz-Merkmale reduziert: {len(feature_cols)}")

    if not args.no_esm:
        pairs, esm_cols = build_esm_multi(
            pairs, args.pca_dims, strict=not args.allow_missing_esm
        )
        feature_cols += esm_cols

    print(f"Paare: {len(pairs)} | Merkmale: {len(feature_cols)}")
    test_n = int((pairs["fold"] == CONFIG["test_fold"]).sum())
    print(f"Test-Fold: {test_n} Paare")

    params_path = Path(args.params) if args.params else ROOT / "models" / "best_params_combined.json"
    raw = json.loads(params_path.read_text())
    # Fallstrick 1: Hyperparameter liegen verschachtelt unter "params".
    params = raw["params"] if "params" in raw else raw
    if not params:
        raise SystemExit(f"Keine Hyperparameter in {params_path}")
    print(f"Hyperparameter: {params_path.name} ({len(params)} Werte)")

    cfg = dict(CONFIG)
    cfg.update({"feature_cols": feature_cols, "model": params, "run_name": name})

    cv = train_cv(pairs, cfg)
    model, test = train_final(pairs, cfg)
    subsets = evaluate_subsets(pairs, model, feature_cols, cfg)

    cv_rmse = float(np.mean([f["rmse"] for f in cv]))
    cv_std = float(np.std([f["rmse"] for f in cv]))

    imp = model.feature_importances_
    total = float(imp.sum()) or 1.0
    share = {
        "esm": sum(v for f, v in zip(feature_cols, imp) if f.startswith("esm")) / total,
        "geometrie": sum(v for f, v in zip(feature_cols, imp)
                         if "geo_" in f or "seq_" in f) / total,
        "n_mut": sum(v for f, v in zip(feature_cols, imp) if f.startswith("n_mut")) / total,
    }

    print(f"\nCV RMSE   : {cv_rmse:.4f} +/- {cv_std:.4f}")
    print(f"Test RMSE : {test['rmse']:.4f}")
    print(f"Test R2   : {test['r2']:.4f}")
    print("\nTeilmengen (Test-Fold):")
    for key, m in subsets.items():
        print(f"  {key:22s} n={m['n']:6d}  RMSE {m['rmse']:.4f}  R2 {m['r2']:+.4f}")
    print("\nImportance-Anteile:")
    for k, v in share.items():
        print(f"  {k:12s} {v*100:5.1f} %")

    out = {
        "run_name": name,
        "encoding": args.encoding,
        "geometry": args.geometry,
        "esm": not args.no_esm,
        "max_k": args.max_k,
        "n_pairs": int(len(pairs)),
        "n_features": len(feature_cols),
        "test_n": test_n,
        "cv": {"rmse_mean": cv_rmse, "rmse_std": cv_std, "per_fold": cv},
        "test": test,
        "subsets": subsets,
        "importance_share": share,
        "params_file": params_path.name,
        "top_features": sorted(
            ({"feature": f, "importance": float(v)} for f, v in zip(feature_cols, imp)),
            key=lambda d: -d["importance"],
        )[:25],
    }
    runs = ROOT / "experiments" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y-%m-%dT%H-%M-%S")
    path = runs / f"{stamp}_{name}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nRun-JSON: {path}")


if __name__ == "__main__":
    main()

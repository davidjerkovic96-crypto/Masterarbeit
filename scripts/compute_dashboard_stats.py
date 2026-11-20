"""
compute_dashboard_stats.py — Datensatz-, Fold- und Feature-Statistiken für das Dashboard.

Läuft die Pipeline bis einschließlich Splitting (ohne ESM, ohne Training) und schreibt
reports/dashboard_stats.json. build_dashboard.py liest diese Datei ein.

Usage:
    conda run -n AI python scripts/compute_dashboard_stats.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import CONFIG  # noqa: E402
from pipeline.data import load_dataset, parse_and_validate_kcat  # noqa: E402
from pipeline.features.classification import classify_entries  # noqa: E402
from pipeline.features.numbering import correct_numbering  # noqa: E402
from pipeline.features.physicochemical import build_pairs, compute_delta_features  # noqa: E402
from pipeline.features.structural import compute_structural_features  # noqa: E402
from pipeline.features.substitution import add_substitution_features  # noqa: E402
from pipeline.splitting import build_protein_level_cv_folds  # noqa: E402

OUT = ROOT / "reports" / "dashboard_stats.json"
TARGET = "delta_log10kcat"
FEATS = CONFIG["feature_cols"]
N_FOLDS, TEST_FOLD = CONFIG["n_folds"], CONFIG["test_fold"]


def _site_ok(seq, pos, aa):
    """Steht an 1-basierter Position `pos` der Sequenz tatsächlich die Aminosäure `aa`?"""
    if not isinstance(seq, str) or pd.isna(pos) or pd.isna(aa):
        return None
    i = int(pos) - 1
    return seq[i].upper() == str(aa).upper() if 0 <= i < len(seq) else False


def _row_site_ok(row):
    """Für mut_mut müssen beide Positionen passen."""
    a = _site_ok(row["wt_sequence"], row["position"], row["wt_aa"])
    if row["pair_type"] == "wt_mut":
        return a
    b = _site_ok(row["wt_sequence"], row["b_position"], row["b_wt_aa"])
    return None if a is None or b is None else bool(a and b)


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def _site_match_stats(clean):
    """Anteil der Paare, deren Mutations-Annotation zur Sequenz passt — je Paartyp."""
    out = {"by_type": []}
    for pt in ("wt_mut", "mut_mut"):
        g = clean[clean.pair_type == pt]
        ok = int((g.site_ok == True).sum())
        out["by_type"].append({
            "pair_type": pt, "n": int(len(g)), "ok": ok, "bad": int(len(g) - ok),
            "bad_share": _r((len(g) - ok) / len(g)) if len(g) else None,
        })
    ok = int((clean.site_ok == True).sum())
    bad = clean[clean.site_ok != True]
    out.update({
        "n": int(len(clean)), "ok": ok, "bad": int(len(clean) - ok),
        "bad_share": _r((len(clean) - ok) / len(clean)),
        "proteins_affected": int(bad["UniprotID"].nunique()),
        "proteins_total": int(clean["UniprotID"].nunique()),
        "y_mean_ok": _r(clean.loc[clean.site_ok == True, TARGET].mean()),
        "y_mean_bad": _r(bad[TARGET].mean()),
        # 5 von 7 Merkmalen lesen Sequenz bzw. Struktur an `position`
        "features_affected": ["window_blosum_conservation", "window_mean_charge",
                              "sasa_at_pos", "sasa_window_mean", "ss_helix"],
    })
    return out


def main():
    df = load_dataset(ROOT / "data" / "df_kcat_final.pkl")
    df = parse_and_validate_kcat(df)
    df = classify_entries(df)
    if CONFIG.get("correct_numbering"):
        df = correct_numbering(df)

    groups = df.groupby(["UniprotID", "KeggReactionID"])
    n_groups_total = groups.ngroups
    n_groups_one_wt = sum(1 for _, g in groups if g["is_wildtype"].sum() == 1)
    n_groups_usable = sum(
        1 for _, g in groups if g["is_wildtype"].sum() == 1 and g["is_single_point_mutation"].any()
    )

    pairs = build_pairs(df, include_mut_mut=CONFIG["include_mut_mut"])
    pairs = compute_delta_features(pairs)
    pairs = add_substitution_features(pairs)
    pairs = compute_structural_features(pairs)
    pairs = build_protein_level_cv_folds(pairs, CONFIG)

    # Wie in den Runs: alle Paare (XGBoost behandelt fehlende Strukturwerte nativ)
    clean = pairs.dropna(subset=[TARGET, "fold"]).copy()
    n_complete = int(pairs.dropna(subset=FEATS + [TARGET]).shape[0])

    # Passt die Mutations-Annotation zur Sequenz? (siehe Spalte "comment on mutation")
    clean["site_ok"] = clean.apply(_row_site_ok, axis=1)

    funnel = [
        {"label": "Einträge im Datensatz", "label_en": "Entries in dataset", "n": int(len(df))},
        {"label": "davon Wildtyp", "label_en": "of which wild type", "n": int(df["is_wildtype"].sum())},
        {"label": "davon Einzelpunkt-Mutanten", "label_en": "of which single-point mutants", "n": int(df["is_single_point_mutation"].sum())},
        {"label": "(Protein, Reaktion)-Gruppen", "label_en": "(protein, reaction) groups", "n": int(n_groups_total)},
        {"label": "Gruppen mit genau 1 WT + ≥1 Mutante", "label_en": "groups with exactly 1 WT + ≥1 mutant", "n": int(n_groups_usable)},
        {"label": "WT→Mutante-Paare", "label_en": "WT→mutant pairs", "n": int((pairs["pair_type"] == "wt_mut").sum())},
        {"label": "Mutante→Mutante-Paare", "label_en": "mutant→mutant pairs", "n": int((pairs["pair_type"] == "mut_mut").sum())},
        {"label": "Paare gesamt (Modell-Input)", "label_en": "pairs total (model input)", "n": int(len(clean))},
        {"label": "davon ohne fehlende Strukturwerte", "label_en": "of which without missing structure values", "n": n_complete},
    ]

    # --- Folds -------------------------------------------------------------
    train_mean = clean.loc[clean["fold"] < N_FOLDS, TARGET].mean()
    folds = []
    for f in range(N_FOLDS + 1):
        sub = clean[clean["fold"] == f]
        rest = clean[(clean["fold"] < N_FOLDS) & (clean["fold"] != f)]
        mu = train_mean if f == TEST_FOLD else rest[TARGET].mean()
        y = sub[TARGET].to_numpy()
        ppp = sub.groupby("UniprotID").size()
        folds.append({
            "fold": f,
            "role": "test" if f == TEST_FOLD else "cv",
            "proteins": int(sub["UniprotID"].nunique()),
            "proteins_assigned": int(pairs.loc[pairs["fold"] == f, "UniprotID"].nunique()),
            "groups": int(sub.groupby(["UniprotID", "KeggReactionID"]).ngroups),
            "pairs": int(len(sub)),
            "wt_mut": int((sub["pair_type"] == "wt_mut").sum()),
            "mut_mut": int((sub["pair_type"] == "mut_mut").sum()),
            "y_mean": _r(y.mean()), "y_std": _r(y.std()),
            "y_q": [_r(q) for q in np.percentile(y, [5, 25, 50, 75, 95])],
            "baseline_rmse": _r(np.sqrt(np.mean((y - mu) ** 2))),
            "top_protein_share": _r(ppp.max() / len(sub)),
            "top5_protein_share": _r(ppp.sort_values(ascending=False).head(5).sum() / len(sub)),
        })

    # Paare pro Protein (Schiefe)
    ppp_all = clean.groupby("UniprotID").size().sort_values(ascending=False)
    cum = ppp_all.cumsum() / ppp_all.sum()
    ppp_stats = {
        "n_proteins": int(len(ppp_all)),
        "median": _r(ppp_all.median(), 1),
        "mean": _r(ppp_all.mean(), 1),
        "max": int(ppp_all.max()),
        "share_top10": _r(cum.iloc[min(9, len(cum) - 1)]),
        "share_top1pct": _r(cum.iloc[max(int(len(cum) * 0.01) - 1, 0)]),
        "proteins_for_50pct": int((cum < 0.5).sum() + 1),
        "buckets": [
            {"label": lab, "n": int(((ppp_all >= lo) & (ppp_all <= hi)).sum())}
            for lab, lo, hi in [("1", 1, 1), ("2–5", 2, 5), ("6–20", 6, 20), ("21–100", 21, 100),
                                ("101–500", 101, 500), (">500", 501, 10**9)]
        ],
    }

    # Ziel-Verteilung
    y_all = clean[TARGET].to_numpy()
    edges = np.arange(-6, 4.01, 0.5)
    hist = {}
    for pt in ("wt_mut", "mut_mut"):
        v = clean.loc[clean["pair_type"] == pt, TARGET].clip(edges[0], edges[-1] - 1e-9)
        hist[pt] = np.histogram(v, bins=edges)[0].tolist()
    target = {
        "mean": _r(y_all.mean()), "std": _r(y_all.std()), "median": _r(np.median(y_all)),
        "share_lt_0": _r((y_all < 0).mean()), "share_lt_m1": _r((y_all < -1).mean()),
        "share_gt_p1": _r((y_all > 1).mean()),
        "wt_mut_mean": _r(clean.loc[clean.pair_type == "wt_mut", TARGET].mean()),
        "wt_mut_std": _r(clean.loc[clean.pair_type == "wt_mut", TARGET].std()),
        "mut_mut_mean": _r(clean.loc[clean.pair_type == "mut_mut", TARGET].mean()),
        "mut_mut_std": _r(clean.loc[clean.pair_type == "mut_mut", TARGET].std()),
        "edges": [_r(e, 2) for e in edges], "hist": hist,
    }

    # Feature-Statistiken (auf allen Paaren vor dropna) + Korrelation mit Ziel
    feat_stats = []
    for c in FEATS + ["delta_hydro", "delta_volume", "delta_charge", "delta_polarity", "window_mean_hydrophobicity", "is_buried"]:
        if c not in pairs.columns:
            continue
        v = pairs[c]
        ok = clean[[c, TARGET]].dropna()
        feat_stats.append({
            "name": c, "in_model": c in FEATS,
            "coverage": _r(v.notna().mean()),
            "mean": _r(v.mean()), "std": _r(v.std()), "min": _r(v.min()), "max": _r(v.max()),
            "pearson": _r(ok[c].corr(ok[TARGET])) if ok[c].std() > 0 else None,
            "spearman": _r(ok[c].corr(ok[TARGET], method="spearman")) if ok[c].std() > 0 else None,
        })

    # Konkrete Beispielpaare (eine WT→Mut, eine Mut→Mut) aus dem Trainingsteil
    def _example(pt):
        sub = clean[(clean.pair_type == pt) & (clean.fold < N_FOLDS) & (clean.site_ok == True)]
        row = sub.iloc[len(sub) // 3]
        seq = row["wt_sequence"] or ""
        p = int(row["position"]) - 1
        lo, hi = max(p - 6, 0), min(p + 7, len(seq))
        return {
            "pair_type": pt, "uniprot": row["UniprotID"], "kegg": row["KeggReactionID"],
            "mutation": re.sub(r"frozenset\(\{'([^']*)'\}\)", r"\1", str(row["Mutation"])), "wt_aa": row["wt_aa"], "mut_aa": row["mut_aa"],
            "position": int(row["position"]),
            "b_position": None if pd.isna(row["b_position"]) else int(row["b_position"]),
            "b_wt_aa": None if pd.isna(row["b_wt_aa"]) else row["b_wt_aa"],
            "b_mut_aa": None if pd.isna(row["b_mut_aa"]) else row["b_mut_aa"],
            "seq_len": int(row["sequence_length"]),
            "context": seq[lo:hi], "context_start": lo + 1, "context_mut_idx": p - lo,
            "wt_log10kcat": _r(row["wt_log10kcat"]), "mut_log10kcat": _r(row["mut_log10kcat"]),
            "target": _r(row[TARGET]), "fold": int(row["fold"]),
            "features": {c: _r(row[c]) for c in FEATS},
        }

    # --- Diagnose: Paartyp-Konfundierung & Test-Set-Zusammensetzung -------------
    from sklearn.metrics import r2_score
    from xgboost import XGBRegressor

    clean["is_wt_mut"] = (clean["pair_type"] == "wt_mut").astype(float)
    tr, te = clean[clean["fold"] < N_FOLDS], clean[clean["fold"] == TEST_FOLD]
    top_pid = te["UniprotID"].value_counts().index[0]
    subsets = {
        "all": np.ones(len(te), bool),
        "wt_mut": (te["pair_type"] == "wt_mut").to_numpy(),
        "mut_mut": (te["pair_type"] == "mut_mut").to_numpy(),
        "top_protein": (te["UniprotID"] == top_pid).to_numpy(),
        "rest": (te["UniprotID"] != top_pid).to_numpy(),
    }
    params = json.loads((ROOT / "models" / "best_params_physchem.json").read_text())["params"]

    def _eval(cols):
        m = XGBRegressor(**params, random_state=CONFIG["seed"], verbosity=0, n_jobs=-1)
        pred = m.fit(tr[cols], tr[TARGET]).predict(te[cols])
        y = te[TARGET].to_numpy()
        return {k: {"rmse": _r(np.sqrt(np.mean((y[s] - pred[s]) ** 2))), "r2": _r(r2_score(y[s], pred[s]))}
                for k, s in subsets.items()}

    within = []
    for c in FEATS:
        row = {"name": c, "pooled": _r(clean[c].corr(clean[TARGET]))}
        for pt, g in clean.groupby("pair_type"):
            row[pt] = _r(g[c].corr(g[TARGET])) if g[c].std() > 0 else None
            row[f"{pt}_mean"] = _r(g[c].mean())
        within.append(row)

    diagnostics = {
        "within_type_corr": within,
        "top_protein": {"id": top_pid, "share": _r((te["UniprotID"] == top_pid).mean()),
                        "pairs": int((te["UniprotID"] == top_pid).sum()),
                        "wt_mut": int(((te["UniprotID"] == top_pid) & (te["pair_type"] == "wt_mut")).sum()),
                        "mut_mut": int(((te["UniprotID"] == top_pid) & (te["pair_type"] == "mut_mut")).sum()),
                        "reactions": int(te.loc[te["UniprotID"] == top_pid, "KeggReactionID"].nunique()),
                        "y_std": _r(te.loc[te["UniprotID"] == top_pid, TARGET].std())},
        "test_subset_n": {k: int(s.sum()) for k, s in subsets.items()},
        "models": [
            {"label": "Nur Paartyp (WT→Mut / Mut→Mut)", "label_en": "Pair type only", "n": 1, "res": _eval(["is_wt_mut"])},
            {"label": "Physchem (7)", "label_en": "Physchem (7)", "n": len(FEATS), "res": _eval(FEATS)},
            {"label": "Physchem ohne window_blosum", "label_en": "Physchem w/o window_blosum", "n": len(FEATS) - 1,
             "res": _eval([c for c in FEATS if c != "window_blosum_conservation"])},
            {"label": "Physchem + Paartyp-Flag", "label_en": "Physchem + pair-type flag", "n": len(FEATS) + 1,
             "res": _eval(FEATS + ["is_wt_mut"])},
        ],
    }

    stats = {
        "diagnostics": diagnostics,
        "config": {"seed": CONFIG["seed"], "n_folds": N_FOLDS, "test_fold": TEST_FOLD,
                   "include_mut_mut": CONFIG["include_mut_mut"], "feature_cols": FEATS},
        "funnel": funnel,
        "folds": folds,
        "train_mean": _r(train_mean),
        "pairs_per_protein": ppp_stats,
        "target": target,
        "features": feat_stats,
        "examples": [_example("wt_mut"), _example("mut_mut")],
        "site_match": _site_match_stats(clean),
    }
    OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Stats geschrieben: {OUT}")
    for f in folds:
        print(f)


if __name__ == "__main__":
    main()

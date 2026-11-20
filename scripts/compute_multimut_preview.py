"""
compute_multimut_preview.py — Vorschau: Erweiterung auf 1–x Mutationen.

Beantwortet drei Fragen für den Dashboard-Abschnitt "Ausblick":
  1. Wie viele Mehrfach-Mutanten liegen im Datensatz (je Anzahl Substitutionen,
     mit und ohne Wildtyp in derselben (UniprotID, KeggReactionID)-Gruppe)?
  2. Wie viele *Paare* entstehen daraus? Das ist nicht dasselbe: ein neuer
     Mutant lässt sich mit jedem bereits vorhandenen Mutanten der Gruppe
     paaren, die Zahl der Mut→Mut-Paare wächst also quadratisch.
  3. Wie sieht der Feature-Vektor aus, wenn die 7 Physchem-Merkmale je
     Mutationsstelle berechnet und dann gepoolt werden?

Zentrale Eigenschaft des Poolings: bei k = 1 sind die gepoolten Werte identisch
mit den heutigen Werten. Die Erweiterung ist damit rein additiv.

Schreibt reports/multimut_preview.json. Trainiert nichts.

Usage:
    conda run -n AI python scripts/compute_multimut_preview.py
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
from pipeline.features.structural import compute_structural_features  # noqa: E402
from pipeline.features.substitution import add_substitution_features  # noqa: E402
from pipeline.splitting import build_protein_level_cv_folds  # noqa: E402

OUT = ROOT / "reports" / "multimut_preview.json"
FEATS = CONFIG["feature_cols"]

# Pooling-Regel je Merkmal. "sum" addiert Effekte mehrerer Substitutionen,
# "mean" beschreibt die typische Lage der Stellen. Bei k = 1 sind beide
# identisch mit dem heutigen Einzelwert.
POOL = {
    "window_blosum_conservation": "mean",
    "rel_position": "mean",
    "window_mean_charge": "mean",
    "blosum62_score": "sum",
    "sasa_at_pos": "mean",
    "sasa_window_mean": "mean",
    "ss_helix": "mean",
}

TOKEN = re.compile(r"[A-Z]\d+[A-Z]")


def _tokens(mut) -> list:
    """Alle Substitutions-Token einer Mutation-Annotation, positionssortiert."""
    if pd.isna(mut):
        return []
    raw = TOKEN.findall(str(mut).strip().upper())
    out = []
    for tok in raw:
        m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", tok)
        if m:
            out.append((m.group(1), int(m.group(2)), m.group(3)))
    return sorted(set(out), key=lambda t: t[1])


def _r(x, n=4):
    if x is None:
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    return None if np.isnan(x) else round(x, n)


def _site_rows(uniprot, kegg, mutation, toks, seq):
    """Eine synthetische wt_mut-Zeile je Mutationsstelle (für die Pipeline-Funktionen)."""
    seq_len = len(seq)
    return [{
        "UniprotID": uniprot,
        "KeggReactionID": kegg,
        "Mutation": mutation,
        "pair_type": "wt_mut",
        "wt_aa": wt_aa,
        "position": int(pos),
        "mut_aa": mut_aa,
        "b_wt_aa": np.nan,
        "b_position": pd.NA,
        "b_mut_aa": np.nan,
        "sequence_length": seq_len,
        "rel_position": int(pos) / seq_len,
        "wt_sequence": seq,
    } for wt_aa, pos, mut_aa in toks]


def _pair_counts(df, kmax):
    """Paare bei Zulassung von bis zu kmax Substitutionen — gleiche Konstruktion
    wie pipeline.features.physicochemical.build_pairs, nur ohne Merkmale.

    Reproduziert bei kmax = 1 exakt die 29 693 Paare der Pipeline.
    """
    rows = []
    for (uniprot, kegg), grp in df.groupby(["UniprotID", "KeggReactionID"]):
        wt_rows = grp[grp["is_wildtype"]]
        if len(wt_rows) != 1:
            continue
        seq = wt_rows.iloc[0]["Sequence"]
        if not isinstance(seq, str) or not seq:
            continue

        cand = []
        for _, r in grp[~grp["is_wildtype"]].iterrows():
            tk = _tokens(r["Mutation"])
            if 1 <= len(tk) <= kmax:
                cand.append(len(tk))

        for k in cand:                                   # WT→Mut
            rows.append({"UniprotID": uniprot, "pair_type": "wt_mut", "k": k})
        for i in range(len(cand)):                       # Mut→Mut (jede mit jeder)
            for j in range(i + 1, len(cand)):
                rows.append({"UniprotID": uniprot, "pair_type": "mut_mut",
                             "k": max(cand[i], cand[j])})

    pairs = pd.DataFrame(rows)
    folded = build_protein_level_cv_folds(pairs, CONFIG)
    test = folded[folded["fold"] == CONFIG["test_fold"]]
    top = test["UniprotID"].value_counts()

    return {
        "kmax": kmax,
        "wt_mut": int((pairs["pair_type"] == "wt_mut").sum()),
        "mut_mut": int((pairs["pair_type"] == "mut_mut").sum()),
        "total": int(len(pairs)),
        "proteins": int(pairs["UniprotID"].nunique()),
        "test_pairs": int(len(test)),
        "test_top_id": str(top.index[0]),
        "test_top_share": _r(top.iloc[0] / len(test)),
    }


def main():
    df = load_dataset(ROOT / "data" / "df_kcat_final.pkl")
    df = parse_and_validate_kcat(df)
    df = classify_entries(df)
    if CONFIG.get("correct_numbering"):
        df = correct_numbering(df)

    # --- 1. Datenlage je Anzahl Substitutionen ---------------------------------
    wt_groups = set(
        df[df["is_wildtype"]].groupby(["UniprotID", "KeggReactionID"]).size().index
    )
    mutants = df[~df["is_wildtype"]].copy()
    mutants["n_sub"] = mutants["Mutation"].apply(lambda m: len(_tokens(m)))
    mutants = mutants[mutants["n_sub"] >= 1]
    mutants["has_wt"] = [
        (u, k) in wt_groups for u, k in zip(mutants["UniprotID"], mutants["KeggReactionID"])
    ]

    counts = []
    for k, grp in mutants.groupby("n_sub"):
        counts.append({
            "k": int(k),
            "entries": int(len(grp)),
            "with_wt": int(grp["has_wt"].sum()),
            "proteins": int(grp.loc[grp["has_wt"], "UniprotID"].nunique()),
        })
    multi = [c for c in counts if c["k"] >= 2]
    totals = {
        "single_with_wt": next(c["with_wt"] for c in counts if c["k"] == 1),
        "multi_entries": sum(c["entries"] for c in multi),
        "multi_with_wt": sum(c["with_wt"] for c in multi),
        "multi_proteins": int(
            mutants.loc[(mutants["n_sub"] >= 2) & mutants["has_wt"], "UniprotID"].nunique()
        ),
        "max_k": int(mutants["n_sub"].max()),
    }
    totals["gain_pct"] = round(totals["multi_with_wt"] / totals["single_with_wt"] * 100, 1)

    # --- 2. Paare je Obergrenze kmax ------------------------------------------
    pair_counts = [_pair_counts(df, k) for k in (1, 2, 3, 4)]
    ref = pair_counts[0]
    for pc in pair_counts:
        pc["d_total"] = pc["total"] - ref["total"]
        pc["d_wt_mut"] = pc["wt_mut"] - ref["wt_mut"]
        pc["d_mut_mut"] = pc["mut_mut"] - ref["mut_mut"]
        pc["growth_pct"] = round((pc["total"] / ref["total"] - 1) * 100, 1)
        pc["growth_wt_mut_pct"] = round((pc["wt_mut"] / ref["wt_mut"] - 1) * 100, 1)
        pc["new_proteins"] = pc["proteins"] - ref["proteins"]

    # --- 3. Beispiel: ein echter Mehrfach-Mutant, Stelle für Stelle -----------
    cand = mutants[mutants["has_wt"] & mutants["n_sub"].between(3, 4)].copy()
    example = None

    for _, row in cand.iterrows():
        seq = row["Sequence"]
        if not isinstance(seq, str) or not seq:
            continue
        toks = _tokens(row["Mutation"])
        if not all(1 <= p <= len(seq) and seq[p - 1].upper() == wt for wt, p, _ in toks):
            continue  # Annotation passt nicht zur Sequenz

        sites = pd.DataFrame(_site_rows(
            row["UniprotID"], row["KeggReactionID"], row["Mutation"], toks, seq))
        sites = add_substitution_features(sites)
        sites = compute_structural_features(sites)
        if sites[FEATS].isna().any().any():
            continue  # keine AlphaFold-Struktur / Lücke

        wt_row = df[
            df["is_wildtype"]
            & (df["UniprotID"] == row["UniprotID"])
            & (df["KeggReactionID"] == row["KeggReactionID"])
        ].iloc[0]

        positions = [int(p) for _, p, _ in toks]
        pooled = {
            f: (float(sites[f].sum()) if POOL[f] == "sum" else float(sites[f].mean()))
            for f in FEATS
        }
        extra = {
            "n_mutations": len(toks),
            "mut_span": (max(positions) - min(positions)) / len(seq),
        }

        example = {
            "uniprot": row["UniprotID"],
            "kegg": row["KeggReactionID"],
            "organism": row.get("Organism"),
            "mutation": "/".join(f"{w}{p}{m}" for w, p, m in toks),
            "seq_len": len(seq),
            "wt_log10kcat": _r(wt_row["geom_kcat_log10"], 3),
            "mut_log10kcat": _r(row["geom_kcat_log10"], 3),
            "target": _r(row["geom_kcat_log10"] - wt_row["geom_kcat_log10"], 3),
            "sites": [{
                "label": f"{w}{p}{m}",
                "position": int(p),
                "features": {f: _r(sites.iloc[i][f]) for f in FEATS},
            } for i, (w, p, m) in enumerate(toks)],
            "pooled": {f: _r(v) for f, v in pooled.items()},
            "extra": {k: _r(v) for k, v in extra.items()},
            "pool_rule": POOL,
        }
        break

    data = {
        "counts": counts,
        "totals": totals,
        "pair_counts": pair_counts,
        "example": example,
        "vector": {
            "today": {"physchem": 7, "esm": 101, "total": 108},
            "pooled": {"physchem": 7, "extra": 2, "esm": 101, "total": 110},
        },
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Geschrieben: {OUT}")
    print(f"  Einzelpunkt mit WT: {totals['single_with_wt']}")
    print(f"  Mehrfach mit WT:    {totals['multi_with_wt']} (+{totals['gain_pct']} %), "
          f"max k = {totals['max_k']}")
    for pc in pair_counts:
        print(f"  k<={pc['kmax']}: {pc['total']:6d} Paare (+{pc['growth_pct']:4} %) | "
              f"WT→Mut {pc['wt_mut']:5d} (+{pc['growth_wt_mut_pct']:4} %) | "
              f"Mut→Mut {pc['mut_mut']:6d} | Test-Fold {pc['test_pairs']:5d}, "
              f"größtes {pc['test_top_id']} {pc['test_top_share']:.3f}")
    print(f"  Beispiel:           {example['mutation'] if example else 'keines gefunden'}")


if __name__ == "__main__":
    main()

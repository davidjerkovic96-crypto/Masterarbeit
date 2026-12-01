# Pipeline Step 2e: Mehrfachmutations-Merkmale (k = 1..4)
"""Feature-Vektor fuer Mutanten mit mehreren Punktmutationen.

Entwurf: docs/plans/2026-12-01-multimut-vektor.md

Kernpunkte:
    * `delta_log10kcat` ist eine Log-Groesse. Unabhaengig wirkende Mutationen addieren sich
      im Log -- die SUMME ist der physikalisch richtige Aggregationsoperator, nicht der
      Mittelwert. Der Mittelwert macht eine Vierfachmutante mit vier mild destabilisierenden
      Substitutionen ununterscheidbar von einer einzelnen.
    * Zwei Kodierungen, beide mit Rueckfall auf das Einzelmutations-Verhalten bei k=1:
        encode_slots  -- feste Plaetze, signierte symmetrische Differenz, NaN-Padding
        encode_stats  -- Summe/Min/Max/Std je Merkmal plus Block der Leitmutation
    * Padding immer mit NaN, nie mit 0: bei Delta-Merkmalen ist 0 ein echter Wert
      ("keine Aenderung"), eine 0 als Fuellwert waere eine Falschaussage. XGBoost
      verarbeitet NaN nativ.
"""

import re
import pathlib
from functools import lru_cache

import numpy as np
import pandas as pd

from .physicochemical import AA_PROPS, GLY_PRO
from .substitution import _blosum62_score, _window_features_for_position
from .structural import _load_sasa, _load_ss, BURIED_THRESHOLD, WINDOW_SIZE
from .numbering import site_matches_sequence

ROOT = pathlib.Path(__file__).parent.parent.parent
STRUCT_DIR = ROOT / "data" / "alphafold_structures"

MUT_RE = re.compile(r"([A-Z])(\d+)([A-Z])")
MAX_K = 4
CONTACT_ANGSTROM = 8.0

# Reihenfolge, auf die beide Kodierungen aufsetzen
SITE_FEATURE_NAMES = [
    "delta_hydro", "delta_volume", "delta_charge", "delta_polarity", "delta_pI",
    "involves_gly_pro",
    "blosum62_score",
    "rel_position",
    "window_mean_hydrophobicity", "window_mean_charge", "window_blosum_conservation",
    "sasa_at_pos", "sasa_window_mean", "is_buried",
    "ss_helix", "ss_sheet",
]

GEO_FEATURE_NAMES = [
    "geo_min_dist", "geo_mean_dist", "geo_max_dist",
    "geo_n_contacts", "seq_min_sep", "seq_mean_sep",
]


# --------------------------------------------------------------------------- Parsing

def parse_mutations(s) -> list:
    """Extrahiere alle Punktmutationen als [(wt_aa, position, mut_aa), ...].

    Sortiert nach Position, dedupliziert. Leere Liste fuer Wildtyp-Annotationen.
    """
    if s is None or (isinstance(s, float) and np.isnan(s)) or pd.isna(s):
        return []
    found = MUT_RE.findall(str(s).strip().upper())
    uniq = {(w, int(p), m) for w, p, m in found}
    return sorted(uniq, key=lambda t: (t[1], t[0], t[2]))


def classify_multimut(df: pd.DataFrame, max_k: int = MAX_K) -> pd.DataFrame:
    """Ergaenze `muts`, `n_mut` und `multimut_reject`.

    multimut_reject ist None fuer brauchbare Zeilen, sonst der Grund:
        "too_many"               k > max_k
        "conflicting_positions"  zwei Mutationen an derselben Position
        "off_sequence"           Position ausserhalb 1..len(Sequence)
    """
    df = df.copy()
    df["muts"] = df["Mutation"].apply(parse_mutations)
    df["n_mut"] = df["muts"].str.len()

    rejects = []
    for muts, seq, is_wt in zip(df["muts"], df["Sequence"], df["is_wildtype"]):
        if is_wt or not muts:
            rejects.append(None)
            continue
        if len(muts) > max_k:
            rejects.append("too_many")
            continue
        positions = [p for _, p, _ in muts]
        if len(set(positions)) != len(positions):
            rejects.append("conflicting_positions")
            continue
        seq_len = len(seq) if isinstance(seq, str) else 0
        if not seq_len or any(not (1 <= p <= seq_len) for p in positions):
            rejects.append("off_sequence")
            continue
        rejects.append(None)

    df["multimut_reject"] = rejects
    return df


def apply_offsets_to_muts(df: pd.DataFrame, offsets: dict) -> pd.DataFrame:
    """Addiere den Protein-Offset auf jede Position in `muts`.

    Die Offsets stammen aus numbering.infer_position_offsets und gelten pro Protein,
    nicht pro Mutation. Setzt `all_sites_match`: passen nach Korrektur alle Stellen
    zur Sequenz?
    """
    df = df.copy()
    off = df["UniprotID"].map(offsets).fillna(0).astype(int)
    df["position_offset"] = off

    new_muts, matches = [], []
    for muts, o, seq, is_wt in zip(df["muts"], off, df["Sequence"], df["is_wildtype"]):
        shifted = [(w, p + int(o), m) for w, p, m in muts]
        new_muts.append(shifted)
        if is_wt or not shifted:
            matches.append(None)
        else:
            matches.append(all(site_matches_sequence(seq, p, w) for w, p, _ in shifted))

    df["muts"] = new_muts
    df["all_sites_match"] = matches
    return df


# ---------------------------------------------------------------------- Paarbildung

def _nesting(a: set, b: set) -> str:
    """Verhaeltnis zweier Mutationsmengen: none | nested | disjoint | overlap."""
    if not a or not b:
        return "none"
    if a < b or b < a:
        return "nested"
    if a & b:
        return "overlap"
    return "disjoint"


def build_pairs_multi(
    df: pd.DataFrame,
    max_k: int = MAX_K,
    include_mut_mut: bool = True,
    correct_numbering: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Baue WT->Mutant- und Mutant->Mutant-Paare fuer k = 1..max_k.

    Ausgeschlossen werden nur Eintraege mit `too_many` (k > max_k) und
    `conflicting_positions` (zwei Mutationen an derselben Position). Eintraege, deren
    Annotation nicht zur Sequenz passt (`off_sequence`), bleiben erhalten und werden
    ueber `all_sites_match` markiert -- sonst wuerden Einzelmutations-Paare wegfallen,
    die die bestehende Pipeline enthaelt, und der Referenzlauf waere nicht mehr
    reproduzierbar (Anti-Ziel der Spec).

    Kanonische Ordnung mut->mut: kleinere Mutationsmenge = A; bei gleicher Groesse die
    nach Position sortiert lexikografisch kleinere.
    """
    from .classification import is_likely_wildtype, classify_entries
    from .numbering import infer_position_offsets

    df = df.copy()
    if "is_wildtype" not in df.columns:
        df["is_wildtype"] = df["Mutation"].apply(is_likely_wildtype)

    df = classify_multimut(df, max_k=max_k)

    offsets = {}
    if correct_numbering:
        base = classify_entries(df) if "is_single_point_mutation" not in df.columns else df
        offsets = infer_position_offsets(base, verbose=verbose)
    df = apply_offsets_to_muts(df, offsets)

    # off_sequence bleibt drin (siehe Docstring): Merkmals-Lookups liefern dort NaN,
    # und XGBoost verarbeitet NaN nativ.
    excluded = df["multimut_reject"].isin(["too_many", "conflicting_positions"])
    usable = df[~excluded]
    rejected = df[excluded]
    if verbose and len(rejected):
        print("  Mehrfachmutanten verworfen: "
              + ", ".join(f"{k}={v}" for k, v in
                          rejected["multimut_reject"].value_counts().items()))

    rows = []
    for (uid, kegg), g in usable.groupby(["UniprotID", "KeggReactionID"]):
        wt_rows = g[g["is_wildtype"]]
        if len(wt_rows) != 1:
            continue
        wt_row = wt_rows.iloc[0]
        if pd.isna(wt_row["geom_kcat_log10"]):
            continue

        seq = wt_row["Sequence"]
        seq = seq if isinstance(seq, str) and seq else None
        seq_len = len(seq) if seq else 1

        mutants = g[(~g["is_wildtype"]) & g["n_mut"].between(1, max_k)
                    & g["geom_kcat_log10"].notna()]
        recs = [
            {"muts": list(r["muts"]), "kcat": float(r["geom_kcat_log10"]),
             "label": r["Mutation"], "match": r["all_sites_match"]}
            for _, r in mutants.iterrows() if r["muts"]
        ]

        def _row(a, b, pair_type):
            sa = set(a["muts"]) if a else set()
            sb = set(b["muts"])
            return {
                "UniprotID": uid,
                "KeggReactionID": kegg,
                "pair_type": pair_type,
                "Mutation": (f"{a['label']}|{b['label']}" if a else b["label"]),
                "muts_a": sorted(sa, key=lambda t: t[1]),
                "muts_b": sorted(sb, key=lambda t: t[1]),
                "n_mut_a": len(sa),
                "n_mut_b": len(sb),
                "nesting_type": _nesting(sa, sb),
                "delta_log10kcat": b["kcat"] - (a["kcat"] if a else wt_row["geom_kcat_log10"]),
                "wt_log10kcat": (a["kcat"] if a else float(wt_row["geom_kcat_log10"])),
                "mut_log10kcat": b["kcat"],
                "wt_sequence": seq,
                "sequence_length": seq_len,
                "all_sites_match_a": (a["match"] if a else None),
                "all_sites_match_b": b["match"],
            }

        for r in recs:
            rows.append(_row(None, r, "wt_mut"))

        if include_mut_mut:
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    ri, rj = recs[i], recs[j]
                    if set(ri["muts"]) == set(rj["muts"]):
                        continue
                    key_i = (len(ri["muts"]), ri["muts"])
                    key_j = (len(rj["muts"]), rj["muts"])
                    a, b = (ri, rj) if key_i <= key_j else (rj, ri)
                    rows.append(_row(a, b, "mut_mut"))

    out = pd.DataFrame(rows)
    if verbose and len(out):
        multi = out["n_mut_a"].gt(1) | out["n_mut_b"].gt(1)
        print(f"  Paare: {len(out)} gesamt, davon {int(multi.sum())} mit k>=2")
    return out

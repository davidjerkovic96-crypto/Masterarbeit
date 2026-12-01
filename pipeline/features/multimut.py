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

    Ausgeschlossen werden Eintraege mit `too_many` (k > max_k),
    `conflicting_positions` (zwei Mutationen an derselben Position) und
    `off_sequence` (eine Position liegt ausserhalb der Sequenz).

    Zu `off_sequence`: Liegt eine Position jenseits des Sequenzendes, laesst sich die
    Mutantensequenz nicht bilden -- es kann also nie ein ESM-Embedding dafuer geben
    (ESM traegt ~88 % der Importance), und die Merkmale an dieser Stelle sind ohnehin
    NaN. Die Zeile tragt damit nichts bei. Im Datensatz betrifft das genau EINEN
    Eintrag (P03962, Q215A/Y271F: Position 271 bei 267 Aminosaeuren, ein
    Annotationsfehler), und der hat k=2 -- der Ausschluss kann also keinen
    Einzelmutations-Pfad beruehren, womit die 5 437 bzw. 24 256 Bestandspaare
    unberuehrt bleiben (Anti-Ziel der Spec). Die Tests in
    tests/test_multimut_pairs.py fixieren das.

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

    excluded = df["multimut_reject"].notna()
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


# ------------------------------------------------- Merkmalsblock pro Mutationsstelle

def site_features(seq, wt_aa: str, pos: int, mut_aa: str, uniprot: str) -> dict:
    """Merkmale EINER Mutationsstelle, zusammengesetzt aus den bestehenden Modulen.

    Vorzeichenkonvention der Delta-Merkmale wie in
    physicochemical.compute_delta_features: prop(wt) - prop(mut).
    Alles, was eine Struktur braucht, ist NaN wenn keine vorliegt.
    """
    wt_aa = str(wt_aa).upper()
    mut_aa = str(mut_aa).upper()
    pos = int(pos)
    out = {}

    for p in ["hydro", "volume", "charge", "polarity", "pI"]:
        out[f"delta_{p}"] = (AA_PROPS.get(wt_aa, {}).get(p, np.nan)
                             - AA_PROPS.get(mut_aa, {}).get(p, np.nan))
    out["involves_gly_pro"] = float(wt_aa in GLY_PRO or mut_aa in GLY_PRO)
    out["blosum62_score"] = _blosum62_score(wt_aa, mut_aa)

    seq_ok = isinstance(seq, str) and len(seq) > 0
    out["rel_position"] = pos / len(seq) if seq_ok else np.nan
    out.update(_window_features_for_position(seq if seq_ok else None, pos))

    sasa = _load_sasa(uniprot)
    if sasa is None:
        out["sasa_at_pos"] = np.nan
        out["sasa_window_mean"] = np.nan
        out["is_buried"] = np.nan
    else:
        rel = sasa.get(pos, np.nan)
        out["sasa_at_pos"] = rel
        out["is_buried"] = (np.nan if np.isnan(rel)
                            else (1.0 if rel < BURIED_THRESHOLD else 0.0))
        win = [sasa[p] for p in range(pos - WINDOW_SIZE, pos + WINDOW_SIZE + 1) if p in sasa]
        out["sasa_window_mean"] = float(np.mean(win)) if win else np.nan

    ss = _load_ss(uniprot)
    ss_at = ss.get(pos) if ss is not None else None
    if ss_at is None:
        out["ss_helix"] = np.nan
        out["ss_sheet"] = np.nan
    else:
        out["ss_helix"] = 1.0 if ss_at == "a" else 0.0
        out["ss_sheet"] = 1.0 if ss_at == "b" else 0.0

    return {k: out[k] for k in SITE_FEATURE_NAMES}


def _blocks(muts, seq, uniprot) -> list:
    return [site_features(seq, w, p, m, uniprot) for w, p, m in muts]


def _lead_index(blocks: list) -> int:
    """Leitmutation: niedrigster BLOSUM62-Score, Gleichstand -> kleinste SASA."""
    def key(i):
        b = blocks[i]
        bl = b["blosum62_score"]
        sa = b["sasa_at_pos"]
        return (np.inf if np.isnan(bl) else bl, np.inf if np.isnan(sa) else sa)
    return min(range(len(blocks)), key=key)


# --------------------------------------------------------------- Kodierung A: Slots

def encode_slots(muts_a, muts_b, seq, uniprot) -> dict:
    """Feste Plaetze ueber die signierte symmetrische Differenz.

    add{i}_<feat>  Mutationen in B aber nicht in A ("hinzugefuegt"), nach Position
    rem{i}_<feat>  Mutationen in A aber nicht in B ("entfernt"), nach Position
    Ungenutzte Slots sind NaN -- nie 0, weil 0 bei Delta-Merkmalen ein echter Wert ist.
    """
    sa, sb = set(muts_a or []), set(muts_b or [])
    added = sorted(sb - sa, key=lambda t: t[1])
    removed = sorted(sa - sb, key=lambda t: t[1])

    out = {"n_mut_a": float(len(sa)), "n_mut_b": float(len(sb))}
    for tag, muts in (("add", added), ("rem", removed)):
        blocks = _blocks(muts, seq, uniprot)
        for i in range(MAX_K):
            b = blocks[i] if i < len(blocks) else None
            for name in SITE_FEATURE_NAMES:
                out[f"{tag}{i + 1}_{name}"] = b[name] if b is not None else np.nan
    return out


# --------------------------------------- Kodierung B: Statistiken + Leitmutation

def _side_stats(muts, seq, uniprot) -> dict:
    """Summe/Min/Max/Std je Merkmal plus Leitmutations-Block fuer EINE Seite.

    Leere Seite (Wildtyp) -> durchgaengig 0. Fuer den Wildtyp IST 0 der korrekte
    Bezugswert, kein Fuellwert: er unterscheidet sich von sich selbst um nichts.
    Damit gilt bei WT->Mutant stat(B) - 0 = stat(B), und der Vektor entspricht exakt
    dem bisherigen Einzelmutations-Verhalten.
    """
    blocks = _blocks(muts, seq, uniprot)
    out = {}
    if not blocks:
        for name in SITE_FEATURE_NAMES:
            for stat in ("sum", "min", "max", "std"):
                out[f"{name}_{stat}"] = 0.0
            out[f"lead_{name}"] = 0.0
        return out

    lead = blocks[_lead_index(blocks)]
    for name in SITE_FEATURE_NAMES:
        vals = np.array([b[name] for b in blocks], dtype=float)
        finite = vals[~np.isnan(vals)]
        if finite.size == 0:
            out[f"{name}_sum"] = np.nan
            out[f"{name}_min"] = np.nan
            out[f"{name}_max"] = np.nan
            out[f"{name}_std"] = np.nan
        else:
            out[f"{name}_sum"] = float(finite.sum())
            out[f"{name}_min"] = float(finite.min())
            out[f"{name}_max"] = float(finite.max())
            out[f"{name}_std"] = float(finite.std()) if finite.size > 1 else 0.0
        out[f"lead_{name}"] = lead[name]
    return out


def encode_stats(muts_a, muts_b, seq, uniprot) -> dict:
    """Statistiken je Merkmal als Differenz B - A, plus Leitmutations-Block.

    Die Summe ist der physikalisch richtige Operator: delta_log10kcat ist eine
    Log-Groesse, unabhaengige Mutationen addieren sich darin. sum(B) - sum(A) ist
    damit die Summe der hinzugefuegten minus die der entfernten Mutationen.
    """
    sa, sb = set(muts_a or []), set(muts_b or [])
    stats_a = _side_stats(sorted(sa, key=lambda t: t[1]), seq, uniprot)
    stats_b = _side_stats(sorted(sb, key=lambda t: t[1]), seq, uniprot)

    out = {"n_mut_a": float(len(sa)), "n_mut_b": float(len(sb))}
    for key in stats_b:
        out[key] = stats_b[key] - stats_a[key]
    return out


# ------------------------------------------------------------------ Geometrieblock

@lru_cache(maxsize=None)
def load_residue_coords(uniprot: str):
    """CB-Koordinaten je Residuum aus der AlphaFold-PDB, CA als Rueckfall.

    Glycin hat kein CB-Atom, ebenso fehlt CB bei unvollstaendigen Residuen -- dort
    tritt CA ein. Spaltenparsing wie scripts/precompute_plddt.py.
    """
    path = STRUCT_DIR / f"{uniprot}.pdb"
    if not path.exists():
        return None
    cb, ca = {}, {}
    try:
        with open(path) as f:
            for line in f:
                if not line.startswith("ATOM"):
                    continue
                atom = line[12:16].strip()
                if atom not in ("CB", "CA"):
                    continue
                res = int(line[22:26])
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                (cb if atom == "CB" else ca)[res] = xyz
    except (ValueError, OSError):
        return None
    if not cb and not ca:
        return None
    coords = dict(ca)
    coords.update(cb)
    return coords


def geometry_features(muts, uniprot: str, prefix: str = "") -> dict:
    """Raeumliche Beziehung der Mutationsstellen EINER Seite.

    Nur ab 2 Stellen definiert, sonst NaN. Nicht zwischen den Seiten differenziert:
    Abstaende voneinander abzuziehen ergibt keine sinnvolle Groesse, und beim
    Differenzieren verloeren die WT->Mutant-Paare ihre Geometrie vollstaendig.
    """
    nan_out = {f"{prefix}{n}": np.nan for n in GEO_FEATURE_NAMES}
    muts = list(muts or [])
    if len(muts) < 2:
        return nan_out

    coords = load_residue_coords(uniprot)
    if coords is None:
        return nan_out

    positions = sorted({int(p) for _, p, _ in muts})
    known = [p for p in positions if p in coords]
    if len(known) < 2:
        return nan_out

    dists, seps = [], []
    for i, pi in enumerate(known):
        for pj in known[i + 1:]:
            a, b = coords[pi], coords[pj]
            dists.append(float(np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                                       + (a[2] - b[2]) ** 2)))
            seps.append(abs(pj - pi))

    return {
        f"{prefix}geo_min_dist": float(np.min(dists)),
        f"{prefix}geo_mean_dist": float(np.mean(dists)),
        f"{prefix}geo_max_dist": float(np.max(dists)),
        f"{prefix}geo_n_contacts": float(sum(1 for d in dists if d < CONTACT_ANGSTROM)),
        f"{prefix}seq_min_sep": float(np.min(seps)),
        f"{prefix}seq_mean_sep": float(np.mean(seps)),
    }

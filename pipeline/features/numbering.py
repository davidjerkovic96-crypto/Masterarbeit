# Pipeline Step 2 (support): Nummerierungs-Offsets zwischen Annotation und Sequenz
"""
Korrigiert systematische Positionsversätze in den Mutations-Annotationen.

Problem: Eine Annotation wie `D362A` behauptet, an Position 362 stehe ein D.
Für rund 12 % der Einträge trifft das nicht zu — die Nummerierung bezieht sich
dann auf das Vorläuferprotein (mit Signalpeptid oder Initiator-Methionin),
während `Sequence` das reife Protein enthält. Der Versatz ist je Protein konstant.

Unkorrigiert lesen fünf der sieben physikochemischen Merkmale sowie
`esm_tok_at_pos` die falsche Sequenz- bzw. Strukturposition.

Belegregeln (konservativ, um Zufallstreffer auszuschließen):
  - Ab 2 verschiedenen Mutationen: Offset wird akzeptiert, wenn er eindeutig ist
    und *alle* Annotationen des Proteins erklärt.
  - Bei genau 1 Mutation: nur Offset +1 oder −1. Ein freier Suchlauf über 161
    Offsets fände bei einer einzelnen Annotation fast immer zufällig einen
    Treffer (p ≈ 1). Die Beschränkung auf ±1 ist dagegen belegt: In dieser
    Gruppe passt 38-mal der Offset +1, bei einer Zufallserwartung von 2,8 —
    das Initiator-Methionin ist die bekannte Ursache.
"""
import numpy as np
import pandas as pd

SEARCH_RANGE = range(-80, 81)
SINGLE_ALLOWED = (1, -1)   # Reihenfolge = Priorität


def _matches(seq: str, pos: int, aa: str, offset: int = 0) -> bool:
    """Steht an 1-basierter Position `pos` (plus Offset) die Aminosäure `aa`?"""
    i = int(pos) - 1 + int(offset)
    return 0 <= i < len(seq) and seq[i].upper() == str(aa).upper()


def site_matches_sequence(seq, pos, aa, offset: int = 0):
    """Wie `_matches`, toleriert aber fehlende Werte (gibt dann None zurück)."""
    if not isinstance(seq, str) or not seq or pd.isna(pos) or pd.isna(aa):
        return None
    return _matches(seq, pos, aa, offset)


def infer_position_offsets(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Schätze je UniprotID einen konstanten Nummerierungs-Offset.

    Erwartet die Spalten UniprotID, Sequence, position, wt_aa, is_wildtype,
    is_single_point_mutation (siehe classify_entries).

    Returns: {UniprotID: offset} — nur Proteine mit Offset != 0.
    """
    mut = df[~df["is_wildtype"] & df["is_single_point_mutation"]]
    mut = mut[mut["wt_aa"].notna() & mut["position"].notna() & mut["Sequence"].notna()]

    offsets, stats = {}, {"ok": 0, "multi": 0, "single": 0, "unresolved": 0}

    for uid, grp in mut.groupby("UniprotID"):
        seq = grp["Sequence"].iloc[0]
        if not isinstance(seq, str) or not seq:
            continue
        sites = sorted({(int(p), str(a).upper()) for p, a in zip(grp["position"], grp["wt_aa"])})

        if all(_matches(seq, p, a) for p, a in sites):
            stats["ok"] += 1
            continue

        if len(sites) >= 2:
            scores = {o: sum(_matches(seq, p, a, o) for p, a in sites) for o in SEARCH_RANGE}
            best = max(scores.values())
            winners = [o for o, c in scores.items() if c == best]
            if best == len(sites) and len(winners) == 1 and winners[0] != 0:
                offsets[uid] = winners[0]
                stats["multi"] += 1
                continue
        else:
            p, a = sites[0]
            hit = next((o for o in SINGLE_ALLOWED if _matches(seq, p, a, o)), None)
            if hit is not None:
                offsets[uid] = hit
                stats["single"] += 1
                continue

        stats["unresolved"] += 1

    if verbose:
        print(f"  Nummerierung: {stats['ok']} Proteine passend, "
              f"{stats['multi']} korrigiert (≥2 Mutationen), "
              f"{stats['single']} korrigiert (1 Mutation, ±1), "
              f"{stats['unresolved']} ungeklärt")
    return offsets


def apply_position_offsets(df: pd.DataFrame, offsets: dict) -> pd.DataFrame:
    """Addiere den Protein-Offset auf `position` und markiere verbleibende Mismatches.

    Neue Spalten:
        position_offset  int    angewandter Versatz (0 = unverändert)
        site_matches     bool   Annotation passt nach Korrektur zur Sequenz
                                (None für Wildtyp-Zeilen und fehlende Werte)
    """
    df = df.copy()
    off = df["UniprotID"].map(offsets).fillna(0).astype(int)
    df["position_offset"] = off

    has_pos = df["position"].notna()
    df.loc[has_pos, "position"] = (
        df.loc[has_pos, "position"].astype(int) + off[has_pos]
    )

    df["site_matches"] = [
        site_matches_sequence(s, p, a)
        for s, p, a in zip(df["Sequence"], df["position"], df["wt_aa"])
    ]
    return df


def correct_numbering(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Offsets schätzen und anwenden (Komfort-Wrapper)."""
    return apply_position_offsets(df, infer_position_offsets(df, verbose=verbose))

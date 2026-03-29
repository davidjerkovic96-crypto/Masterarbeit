# Pipeline Step 2a: Physicochemical Delta-Features
import numpy as np
import pandas as pd

# Kyte & Doolittle (1982), J. Mol. Biol. 157:105
# Polarity: Grantham (1974), Science 185:862
# pI: standard isoelectric points at pH 7 (Lehninger)
AA_PROPS = {
    "A": {"hydro": 1.8,  "volume": 88.6,  "charge": 0,    "polarity": 8.1,  "pI": 6.00},
    "C": {"hydro": 2.5,  "volume": 108.5, "charge": 0,    "polarity": 5.5,  "pI": 5.07},
    "D": {"hydro": -3.5, "volume": 111.1, "charge": -1,   "polarity": 13.0, "pI": 2.77},
    "E": {"hydro": -3.5, "volume": 138.4, "charge": -1,   "polarity": 12.3, "pI": 3.22},
    "F": {"hydro": 2.8,  "volume": 189.9, "charge": 0,    "polarity": 5.2,  "pI": 5.48},
    "G": {"hydro": -0.4, "volume": 60.1,  "charge": 0,    "polarity": 9.0,  "pI": 5.97},
    "H": {"hydro": -3.2, "volume": 153.2, "charge": 0.1,  "polarity": 10.4, "pI": 7.59},
    "I": {"hydro": 4.5,  "volume": 166.7, "charge": 0,    "polarity": 5.2,  "pI": 6.02},
    "K": {"hydro": -3.9, "volume": 168.6, "charge": +1,   "polarity": 11.3, "pI": 9.74},
    "L": {"hydro": 3.8,  "volume": 166.7, "charge": 0,    "polarity": 4.9,  "pI": 5.98},
    "M": {"hydro": 1.9,  "volume": 162.9, "charge": 0,    "polarity": 5.7,  "pI": 5.74},
    "N": {"hydro": -3.5, "volume": 114.1, "charge": 0,    "polarity": 11.6, "pI": 5.41},
    "P": {"hydro": -1.6, "volume": 112.7, "charge": 0,    "polarity": 8.0,  "pI": 6.30},
    "Q": {"hydro": -3.5, "volume": 143.8, "charge": 0,    "polarity": 10.5, "pI": 5.65},
    "R": {"hydro": -4.5, "volume": 173.4, "charge": +1,   "polarity": 10.5, "pI": 10.76},
    "S": {"hydro": -0.8, "volume": 89.0,  "charge": 0,    "polarity": 9.2,  "pI": 5.68},
    "T": {"hydro": -0.7, "volume": 116.1, "charge": 0,    "polarity": 8.6,  "pI": 5.60},
    "V": {"hydro": 4.2,  "volume": 140.0, "charge": 0,    "polarity": 5.9,  "pI": 5.96},
    "W": {"hydro": -0.9, "volume": 227.8, "charge": 0,    "polarity": 5.4,  "pI": 5.89},
    "Y": {"hydro": -1.3, "volume": 193.6, "charge": 0,    "polarity": 6.2,  "pI": 5.66},
}

# Glycine and proline are structural disruptors (helix-breakers / over-flexible)
GLY_PRO = frozenset({"G", "P"})


def _build_wt_mut_pairs(df: pd.DataFrame) -> list:
    """Build WT-mutant pairs, restricted to single-point mutations."""
    pairs_list = []

    for (uniprot, kegg), group in df.groupby(["UniprotID", "KeggReactionID"]):
        wt_rows = group[group["is_wildtype"]]
        if len(wt_rows) != 1:
            continue

        wt_row = wt_rows.iloc[0]
        wt_log = wt_row["geom_kcat_log10"]
        seq = wt_row["Sequence"]
        seq_len = len(seq) if pd.notna(seq) and isinstance(seq, str) else 1

        single_mutants = group[group["is_single_point_mutation"]]

        for _, mut_row in single_mutants.iterrows():
            if pd.isna(mut_row["wt_aa"]) or pd.isna(mut_row["position"]):
                continue

            pairs_list.append({
                "UniprotID": uniprot,
                "KeggReactionID": kegg,
                "Mutation": mut_row["Mutation"],
                "pair_type": "wt_mut",
                "wt_aa": mut_row["wt_aa"],
                "position": int(mut_row["position"]),
                "mut_aa": mut_row["mut_aa"],
                "b_wt_aa": np.nan,
                "b_position": np.nan,
                "b_mut_aa": np.nan,
                "delta_log10kcat": mut_row["geom_kcat_log10"] - wt_log,
                "wt_log10kcat": wt_log,
                "mut_log10kcat": mut_row["geom_kcat_log10"],
                "sequence_length": seq_len,
                "rel_position": int(mut_row["position"]) / seq_len,
                "wt_sequence": seq if (pd.notna(seq) and isinstance(seq, str)) else None,
            })

    return pairs_list


def _build_mut_mut_pairs(df: pd.DataFrame) -> list:
    """Build mutant-mutant pairs (single-point only, one direction: lower pos = A)."""
    pairs_list = []

    for (uniprot, kegg), group in df.groupby(["UniprotID", "KeggReactionID"]):
        wt_rows = group[group["is_wildtype"]]
        if len(wt_rows) != 1:
            continue

        wt_row = wt_rows.iloc[0]
        seq = wt_row["Sequence"]
        seq_len = len(seq) if pd.notna(seq) and isinstance(seq, str) else 1

        single_mutants = group[group["is_single_point_mutation"]]

        records = []
        for _, mut_row in single_mutants.iterrows():
            if pd.isna(mut_row["wt_aa"]) or pd.isna(mut_row["position"]):
                continue
            records.append(mut_row)

        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                ri, rj = records[i], records[j]
                pos_i, pos_j = int(ri["position"]), int(rj["position"])

                # Canonical: lower position = A; tie-break alphabetical by mut_aa
                if pos_i < pos_j:
                    rA, rB = ri, rj
                elif pos_i > pos_j:
                    rA, rB = rj, ri
                else:
                    if ri["mut_aa"] <= rj["mut_aa"]:
                        rA, rB = ri, rj
                    else:
                        rA, rB = rj, ri

                pos_A = int(rA["position"])
                pos_B = int(rB["position"])
                rel_A = pos_A / seq_len
                rel_B = pos_B / seq_len

                pairs_list.append({
                    "UniprotID": uniprot,
                    "KeggReactionID": kegg,
                    "Mutation": f"{rA['Mutation']}|{rB['Mutation']}",
                    "pair_type": "mut_mut",
                    "wt_aa": rA["wt_aa"],
                    "position": pos_A,
                    "mut_aa": rA["mut_aa"],
                    "b_wt_aa": rB["wt_aa"],
                    "b_position": pos_B,
                    "b_mut_aa": rB["mut_aa"],
                    "delta_log10kcat": rB["geom_kcat_log10"] - rA["geom_kcat_log10"],
                    "wt_log10kcat": rA["geom_kcat_log10"],
                    "mut_log10kcat": rB["geom_kcat_log10"],
                    "sequence_length": seq_len,
                    "rel_position": abs(rel_B - rel_A),
                    "wt_sequence": seq if (pd.notna(seq) and isinstance(seq, str)) else None,
                })

    return pairs_list


def build_pairs(df: pd.DataFrame, include_mut_mut: bool = True) -> pd.DataFrame:
    """Build WT-mutant (and optionally mutant-mutant) pairs from the classified DataFrame.

    Requires `is_single_point_mutation` column — produced by classify_entries().
    For mut/mut pairs, canonical ordering: lower position = A (reference), higher = B (target).
    Tie-break on equal position: alphabetical by mut_aa.
    delta_log10kcat = log10(kcat_B) - log10(kcat_A).
    """
    if "is_single_point_mutation" not in df.columns:
        raise ValueError(
            "`is_single_point_mutation` column missing. Re-run classify_entries()."
        )

    wt_mut = _build_wt_mut_pairs(df)
    all_pairs = wt_mut + (_build_mut_mut_pairs(df) if include_mut_mut else [])

    if not all_pairs:
        return pd.DataFrame()

    result = pd.DataFrame(all_pairs)
    result["position"] = result["position"].astype("Int64")
    result["b_position"] = result["b_position"].astype("Int64")
    return result


def compute_delta_features(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Add delta_hydro, delta_volume, delta_charge columns to pairs_df.

    wt_mut: prop(wt_aa) - prop(mut_aa)
    mut_mut: [prop(b_wt_aa) - prop(b_mut_aa)] - [prop(wt_aa) - prop(mut_aa)]
             (delta-of-delta: B substitution effect relative to A substitution effect)
    """
    pairs_df = pairs_df.copy()

    def _prop_delta(wt, mut, prop):
        return AA_PROPS.get(wt, {}).get(prop, np.nan) - AA_PROPS.get(mut, {}).get(prop, np.nan)

    def _delta_row(row):
        pt = row.get("pair_type", "wt_mut")
        wt, mu = row["wt_aa"], row["mut_aa"]
        out = {}

        # Continuous delta features (same delta-of-delta logic for mut_mut)
        for p in ["hydro", "volume", "charge", "polarity", "pI"]:
            if pt == "wt_mut":
                out[f"delta_{p}"] = _prop_delta(wt, mu, p)
            else:
                dA = _prop_delta(wt, mu, p)
                dB = _prop_delta(row["b_wt_aa"], row["b_mut_aa"], p)
                out[f"delta_{p}"] = dB - dA

        # Gly/Pro involvement: 1 if any residue in the substitution is G or P
        if pt == "wt_mut":
            out["involves_gly_pro"] = int(wt in GLY_PRO or mu in GLY_PRO)
        else:
            out["involves_gly_pro"] = int(
                wt in GLY_PRO or mu in GLY_PRO
                or row["b_wt_aa"] in GLY_PRO or row["b_mut_aa"] in GLY_PRO
            )

        return pd.Series(out)

    delta_features = pairs_df.apply(_delta_row, axis=1)
    return pd.concat([pairs_df, delta_features], axis=1)

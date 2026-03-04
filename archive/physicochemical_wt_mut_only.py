import numpy as np
import pandas as pd

# Kyte & Doolittle (1982), J. Mol. Biol. 157:105
AA_PROPS = {
    "A": {"hydro": 1.8,  "volume": 88.6,  "charge": 0},
    "C": {"hydro": 2.5,  "volume": 108.5, "charge": 0},
    "D": {"hydro": -3.5, "volume": 111.1, "charge": -1},
    "E": {"hydro": -3.5, "volume": 138.4, "charge": -1},
    "F": {"hydro": 2.8,  "volume": 189.9, "charge": 0},
    "G": {"hydro": -0.4, "volume": 60.1,  "charge": 0},
    "H": {"hydro": -3.2, "volume": 153.2, "charge": 0.1},
    "I": {"hydro": 4.5,  "volume": 166.7, "charge": 0},
    "K": {"hydro": -3.9, "volume": 168.6, "charge": +1},
    "L": {"hydro": 3.8,  "volume": 166.7, "charge": 0},
    "M": {"hydro": 1.9,  "volume": 162.9, "charge": 0},
    "N": {"hydro": -3.5, "volume": 114.1, "charge": 0},
    "P": {"hydro": -1.6, "volume": 112.7, "charge": 0},
    "Q": {"hydro": -3.5, "volume": 143.8, "charge": 0},
    "R": {"hydro": -4.5, "volume": 173.4, "charge": +1},
    "S": {"hydro": -0.8, "volume": 89.0,  "charge": 0},
    "T": {"hydro": -0.7, "volume": 116.1, "charge": 0},
    "V": {"hydro": 4.2,  "volume": 140.0, "charge": 0},
    "W": {"hydro": -0.9, "volume": 227.8, "charge": 0},
    "Y": {"hydro": -1.3, "volume": 193.6, "charge": 0},
}


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Build WT-mutant pairs from the classified DataFrame.

    For each (UniprotID, KeggReactionID) group with exactly one wildtype,
    pairs each mutant with that wildtype and computes delta_log10kcat.
    """
    pairs_list = []

    for (uniprot, kegg), group in df.groupby(["UniprotID", "KeggReactionID"]):
        wt_rows = group[group["is_wildtype"]]
        if len(wt_rows) != 1:
            continue

        wt_row = wt_rows.iloc[0]
        wt_log = wt_row["geom_kcat_log10"]
        seq = wt_row["Sequence"]
        seq_len = len(seq) if pd.notna(seq) and isinstance(seq, str) else 1

        for _, mut_row in group[group["is_mutant"]].iterrows():
            if pd.isna(mut_row["wt_aa"]) or pd.isna(mut_row["position"]):
                continue

            pairs_list.append({
                "UniprotID": uniprot,
                "KeggReactionID": kegg,
                "Mutation": mut_row["Mutation"],
                "wt_aa": mut_row["wt_aa"],
                "position": mut_row["position"],
                "mut_aa": mut_row["mut_aa"],
                "delta_log10kcat": mut_row["geom_kcat_log10"] - wt_log,
                "wt_log10kcat": wt_log,
                "mut_log10kcat": mut_row["geom_kcat_log10"],
                "sequence_length": seq_len,
                "rel_position": mut_row["position"] / seq_len,
                "wt_sequence": seq if (pd.notna(seq) and isinstance(seq, str)) else None,
            })

    return pd.DataFrame(pairs_list)


def compute_delta_features(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Add delta_hydro, delta_volume, delta_charge columns to pairs_df."""
    pairs_df = pairs_df.copy()

    def _delta_row(row):
        wt = row["wt_aa"]
        mut = row["mut_aa"]
        return pd.Series({
            "delta_hydro": AA_PROPS.get(wt, {}).get("hydro", np.nan)
                         - AA_PROPS.get(mut, {}).get("hydro", np.nan),
            "delta_volume": AA_PROPS.get(wt, {}).get("volume", np.nan)
                          - AA_PROPS.get(mut, {}).get("volume", np.nan),
            "delta_charge": AA_PROPS.get(wt, {}).get("charge", np.nan)
                          - AA_PROPS.get(mut, {}).get("charge", np.nan),
        })

    delta_features = pairs_df.apply(_delta_row, axis=1)
    return pd.concat([pairs_df, delta_features], axis=1)

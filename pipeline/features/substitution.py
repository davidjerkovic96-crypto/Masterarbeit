# Pipeline Step 2d: Substitution Features (BLOSUM62 + Window Properties)
"""
Substitution features: BLOSUM62 score + local sequence window properties.

Requires biopython (pip install biopython).
Requires pairs_df to have a `wt_sequence` column — produced by build_pairs().
"""
import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices

from pipeline.features.physicochemical import AA_PROPS

# Load once at import time
_BLOSUM62 = substitution_matrices.load("BLOSUM62")

# Simplified charge at pH 7: only the sign matters for local context
_WINDOW_CHARGE = {"R": 1, "K": 1, "D": -1, "E": -1}

WINDOW_RADIUS = 2


# ---------------------------------------------------------------------------
# Per-row helpers
# ---------------------------------------------------------------------------

def _blosum62_score(wt_aa: str, mut_aa: str) -> float:
    """BLOSUM62 score for wt->mut substitution.

    Returns 0.0 if wt_aa == mut_aa (synonymous) or if either AA is not in
    the matrix (non-standard residue).
    """
    if wt_aa == mut_aa:
        return 0.0
    try:
        return float(_BLOSUM62[wt_aa, mut_aa])
    except (KeyError, IndexError):
        return 0.0


def _window_features_for_position(seq: str, pos) -> dict:
    """Compute three local-context features for the ±WINDOW_RADIUS neighbourhood.

    Args:
        seq: full protein sequence string
        pos: 1-indexed position (int or float)

    Returns dict with keys: window_mean_hydrophobicity, window_mean_charge,
    window_blosum_conservation.
    """
    nan_result = {
        "window_mean_hydrophobicity": np.nan,
        "window_mean_charge": np.nan,
        "window_blosum_conservation": np.nan,
    }

    if not isinstance(seq, str) or pd.isna(pos):
        return nan_result

    pos_0 = int(pos) - 1  # convert to 0-indexed
    seq_len = len(seq)

    if not (0 <= pos_0 < seq_len):
        return nan_result

    # Window indices ±WINDOW_RADIUS, excluding the mutation site itself
    indices = [
        i for i in range(pos_0 - WINDOW_RADIUS, pos_0 + WINDOW_RADIUS + 1)
        if i != pos_0 and 0 <= i < seq_len
    ]

    if not indices:
        return nan_result

    window_aas = [seq[i].upper() for i in indices]

    hydros = [AA_PROPS[aa]["hydro"] for aa in window_aas if aa in AA_PROPS]
    charges = [_WINDOW_CHARGE.get(aa, 0) for aa in window_aas]

    conserv = []
    for aa in window_aas:
        try:
            conserv.append(float(_BLOSUM62[aa, aa]))
        except (KeyError, IndexError):
            pass

    return {
        "window_mean_hydrophobicity": float(np.mean(hydros)) if hydros else np.nan,
        "window_mean_charge": float(np.mean(charges)),
        "window_blosum_conservation": float(np.mean(conserv)) if conserv else np.nan,
    }


def _window_features(row) -> pd.Series:
    """Compute local-context features, dispatching on pair_type.

    wt_mut: window features at `position` (existing behaviour).
    mut_mut: feat(b_position) − feat(position) for each of the 3 window metrics.
    """
    seq = row.get("wt_sequence") if hasattr(row, "get") else row["wt_sequence"]
    pt = row.get("pair_type", "wt_mut") if hasattr(row, "get") else row["pair_type"]

    if pt == "wt_mut":
        return pd.Series(_window_features_for_position(seq, row["position"]))

    # mut_mut: delta of window features
    feats_A = _window_features_for_position(seq, row["position"])
    feats_B = _window_features_for_position(seq, row["b_position"])
    keys = ["window_mean_hydrophobicity", "window_mean_charge", "window_blosum_conservation"]
    result = {}
    for k in keys:
        a, b = feats_A[k], feats_B[k]
        result[k] = (b - a) if (not np.isnan(a) and not np.isnan(b)) else np.nan
    return pd.Series(result)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def add_substitution_features(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Add BLOSUM62 and local window features to pairs_df.

    New columns:
      blosum62_score             — BLOSUM62 substitution score
      window_mean_hydrophobicity — mean hydrophobicity of ±WINDOW_RADIUS window
      window_mean_charge         — mean charge of ±WINDOW_RADIUS window
      window_blosum_conservation — mean BLOSUM62 self-score of ±WINDOW_RADIUS window

    For wt_mut rows: features computed at the single mutation site.
    For mut_mut rows: features computed as (B features) - (A features).

    Requires `wt_aa`, `mut_aa`, `position`, `wt_sequence`, and `pair_type` columns.
    """
    if "wt_sequence" not in pairs_df.columns:
        raise ValueError(
            "`wt_sequence` column missing from pairs_df. "
            "Re-run build_pairs() with the updated physicochemical.py."
        )

    pairs_df = pairs_df.copy()

    pairs_df["blosum62_score"] = pairs_df.apply(
        lambda row: (
            _blosum62_score(row["wt_aa"], row["mut_aa"])
            if row.get("pair_type", "wt_mut") == "wt_mut"
            else _blosum62_score(row["b_wt_aa"], row["b_mut_aa"])
                 - _blosum62_score(row["wt_aa"], row["mut_aa"])
        ),
        axis=1,
    )
    pairs_df["abs_blosum62"] = pairs_df["blosum62_score"].abs()

    window_cols = pairs_df.apply(_window_features, axis=1)
    return pd.concat([pairs_df, window_cols], axis=1)

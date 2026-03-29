# Pipeline Step 2b: Structural Features (SASA, pLDDT, Secondary Structure)
"""
Structural features derived from AlphaFold2 structures.

Currently implemented:
    sasa_at_pos      -- relative solvent accessibility (0=buried, 1=exposed) at mutation position
    sasa_window_mean -- mean relative SASA in a +/-WINDOW_SIZE window around the mutation
    is_buried        -- binary: relative SASA < 0.20
    ss_helix         -- 1.0 if mutation position is in an alpha-helix, else 0.0
    ss_sheet         -- 1.0 if mutation position is in a beta-sheet, else 0.0
                        (coil/loop is the reference: both ss_helix and ss_sheet = 0)

Precomputed files:
    data/sasa/{UniprotID}.json               (scripts/precompute_sasa.py)
    data/secondary_structure/{UniprotID}.json (scripts/precompute_secondary_structure.py)
"""

import json
import pathlib
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT  = pathlib.Path(__file__).parent.parent.parent
SASA_DIR = ROOT / "data" / "sasa"
SS_DIR   = ROOT / "data" / "secondary_structure"

BURIED_THRESHOLD = 0.20   # relative SASA below this -> buried
WINDOW_SIZE      = 3      # +/- residues for sasa_window_mean


@lru_cache(maxsize=None)
def _load_sasa(uid: str) -> dict[int, float] | None:
    path = SASA_DIR / f"{uid}.json"
    if not path.exists():
        return None
    with open(path) as f:
        raw = json.load(f)
    return {int(k): float(v) for k, v in raw.items()}


@lru_cache(maxsize=None)
def _load_ss(uid: str) -> dict[int, str] | None:
    path = SS_DIR / f"{uid}.json"
    if not path.exists():
        return None
    with open(path) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def compute_structural_features(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add AlphaFold2-derived structural features to pairs_df.

    New columns:
        sasa_at_pos      float   relative SASA at mutation position (0=buried, 1=exposed)
        sasa_window_mean float   mean relative SASA in +/-3 window around mutation
        is_buried        float   1.0 if sasa_at_pos < 0.20, else 0.0
        ss_helix         float   1.0 if position is in alpha-helix, else 0.0
        ss_sheet         float   1.0 if position is in beta-sheet, else 0.0

    All NaN if AlphaFold structure not available.
    For mut_mut pairs the primary mutation position (row['position']) is used.
    """
    sasa_vals        = []
    sasa_window_vals = []
    is_buried_vals   = []
    ss_helix_vals    = []
    ss_sheet_vals    = []
    missing_sasa     = 0
    missing_ss       = 0

    for _, row in pairs_df.iterrows():
        uid      = row["UniprotID"]
        position = int(row["position"])

        # --- SASA ---
        sasa_dict = _load_sasa(uid)
        if sasa_dict is None:
            sasa_vals.append(np.nan)
            sasa_window_vals.append(np.nan)
            is_buried_vals.append(np.nan)
            missing_sasa += 1
        else:
            rel_sasa = sasa_dict.get(position, np.nan)
            sasa_vals.append(rel_sasa)
            is_buried_vals.append(
                np.nan if np.isnan(rel_sasa)
                else (1.0 if rel_sasa < BURIED_THRESHOLD else 0.0)
            )
            window_vals = [
                sasa_dict[p]
                for p in range(position - WINDOW_SIZE, position + WINDOW_SIZE + 1)
                if p in sasa_dict
            ]
            sasa_window_vals.append(float(np.mean(window_vals)) if window_vals else np.nan)

        # --- Secondary structure ---
        ss_dict = _load_ss(uid)
        if ss_dict is None:
            ss_helix_vals.append(np.nan)
            ss_sheet_vals.append(np.nan)
            missing_ss += 1
        else:
            ss = ss_dict.get(position, None)
            if ss is None:
                ss_helix_vals.append(np.nan)
                ss_sheet_vals.append(np.nan)
            else:
                ss_helix_vals.append(1.0 if ss == "a" else 0.0)
                ss_sheet_vals.append(1.0 if ss == "b" else 0.0)

    pairs_df = pairs_df.copy()
    pairs_df["sasa_at_pos"]      = sasa_vals
    pairs_df["sasa_window_mean"] = sasa_window_vals
    pairs_df["is_buried"]        = is_buried_vals
    pairs_df["ss_helix"]         = ss_helix_vals
    pairs_df["ss_sheet"]         = ss_sheet_vals

    sasa_cov = pairs_df["sasa_at_pos"].notna().mean()
    ss_cov   = pairs_df["ss_helix"].notna().mean()
    buried_frac = (pairs_df["is_buried"] == 1.0).sum() / max(pairs_df["is_buried"].notna().sum(), 1)
    helix_frac  = (pairs_df["ss_helix"]  == 1.0).sum() / max(pairs_df["ss_helix"].notna().sum(), 1)
    sheet_frac  = (pairs_df["ss_sheet"]  == 1.0).sum() / max(pairs_df["ss_sheet"].notna().sum(), 1)
    print(f"  SASA coverage: {sasa_cov:.1%}  |  buried: {buried_frac:.1%}")
    print(f"  SS   coverage: {ss_cov:.1%}  |  helix: {helix_frac:.1%}  sheet: {sheet_frac:.1%}")

    return pairs_df


# backward-compatible alias
compute_sasa_features = compute_structural_features

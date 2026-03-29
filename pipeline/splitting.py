# Pipeline Step 3: Protein-Level CV Splitting
import numpy as np
import pandas as pd


def build_protein_level_cv_folds(pairs_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Assign folds at the UniprotID level to prevent protein-level leakage.

    All pairs sharing the same UniprotID are assigned to the same fold,
    regardless of which reaction they belong to. This means the model never
    sees any mutation data from a protein during training if that protein
    is in the test set — a strictly stronger guarantee than group-level splits.

    Folds 0..(n_folds-1) are used for CV; fold n_folds is the external test set.
    """
    n_folds = config["n_folds"]
    n_splits = n_folds + 1  # CV folds + test set
    seed = config["seed"]

    rng = np.random.default_rng(seed)
    pairs_df = pairs_df.copy()
    pairs_df["fold"] = -1

    unique_uniprots = pairs_df["UniprotID"].unique()
    shuffled = rng.permutation(unique_uniprots)

    for i, uniprot_id in enumerate(shuffled):
        fold = i % n_splits
        pairs_df.loc[pairs_df["UniprotID"] == uniprot_id, "fold"] = fold

    assert (pairs_df["fold"] == -1).sum() == 0, "Some entries were not assigned a fold!"
    return pairs_df


# Backward-compatible alias so existing notebooks keep working
build_within_group_cv_folds = build_protein_level_cv_folds

import numpy as np
import pandas as pd


def build_within_group_cv_folds(pairs_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Assign each mutant to a fold using within-group round-robin shuffling.

    Folds 0..(n_folds-1) are used for CV; fold n_folds is the external test set.
    """
    n_folds = config["n_folds"]
    n_splits = n_folds + 1  # CV folds + test set
    seed = config["seed"]

    rng = np.random.default_rng(seed)
    pairs_df = pairs_df.copy()
    pairs_df["fold"] = -1

    for (_, _), group_idx in pairs_df.groupby(["UniprotID", "KeggReactionID"]).groups.items():
        n_mutants = len(group_idx)
        shuffled = rng.permutation(group_idx)
        folds = np.array([i % n_splits for i in range(n_mutants)])
        pairs_df.loc[shuffled, "fold"] = folds

    assert (pairs_df["fold"] == -1).sum() == 0, "Some entries were not assigned a fold!"
    return pairs_df

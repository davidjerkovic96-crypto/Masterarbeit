CONFIG = {
    "data_path": "../data/df_kcat_final.pkl",
    "seed": 42,
    "n_folds": 5,
    "test_fold": 5,
    "feature_cols": [
        "delta_hydro", "delta_volume", "delta_charge", "rel_position",
        "blosum62_score",
        "window_mean_hydrophobicity", "window_mean_charge", "window_blosum_conservation",
    ],
    "model": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
    },
    "include_mut_mut": True,
    "run_name": "wt_mut_and_mut_mut_single_point",
}

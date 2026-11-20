# Pipeline Config: Global Constants & Hyperparameters
CONFIG = {
    "data_path": "../data/df_kcat_final.pkl",
    "seed": 42,
    "n_folds": 5,
    "test_fold": 5,
    "feature_cols": [
        # Evolutionary conservation (strongest feature)
        "window_blosum_conservation",
        # Sequence-level
        "rel_position",
        "window_mean_charge",
        "blosum62_score",
        # Structural (AlphaFold2)
        "sasa_at_pos",
        "sasa_window_mean",
        "ss_helix",
    ],
    "model": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
    },
    "include_mut_mut": True,
    # Positionsversaetze zwischen Mutations-Annotation und Sequenz je Protein korrigieren
    # (pipeline/features/numbering.py). False = Stand der Runs bis 2026-11-19.
    "correct_numbering": True,
    "split_strategy": "protein_level",  # UniprotID-level: all reactions of a protein stay in one split
    "run_name": "physchem_structural_7feat",
}

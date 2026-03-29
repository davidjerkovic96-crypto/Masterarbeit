# Pipeline Step 1: Data Loading & Validation
import pickle
import numpy as np
import pandas as pd


def ensure_float_list(lst):
    """Convert a list-like to a clean list of floats, dropping NaN/None."""
    if not isinstance(lst, (list, tuple)):
        return []
    try:
        return [float(x) for x in lst
                if x is not None and not (isinstance(x, float) and np.isnan(x))]
    except (ValueError, TypeError):
        return []


def load_dataset(path: str) -> pd.DataFrame:
    """Load the pickled DataFrame from disk."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, pd.DataFrame):
        raise ValueError(f"Expected DataFrame, got {type(data)}")
    return data


def parse_and_validate_kcat(df: pd.DataFrame) -> pd.DataFrame:
    """Parse kcat lists, compute n_measures and log10kcat_mean."""
    df = df.copy()
    df["kcat_parsed"] = df["kcat"].apply(ensure_float_list)
    df["log10kcat_parsed"] = df["log10kcat"].apply(ensure_float_list)
    df["n_measures"] = df["kcat_parsed"].str.len()
    df["log10kcat_mean"] = df["log10kcat_parsed"].apply(
        lambda x: np.mean(x) if len(x) > 0 else np.nan
    )
    df["geom_kcat_log10"] = pd.to_numeric(df["geom_kcat_log10"], errors="coerce")
    return df

# Pipeline Step 2 (support): Wildtype/Mutant Classification
import re
import pandas as pd


def is_likely_wildtype(mut) -> bool:
    """Return True if the mutation annotation indicates a wildtype entry."""
    if pd.isna(mut):
        return True
    s = str(mut).strip()
    if s in ["()", "() ", "( )", "wildtype", "WT", "Native", "Reference", ""]:
        return True
    if not re.search(r"\d", s):
        return True
    return False


def is_likely_mutant(mut) -> bool:
    """Return True if the mutation annotation matches a point-mutation pattern."""
    if pd.isna(mut):
        return False
    s = str(mut).strip().upper()
    return bool(re.search(r"[A-Z]\d+[A-Z]", s))


def is_single_point_mutation(mut) -> bool:
    """True iff Mutation encodes exactly one point mutation matching [A-Z]\\d+[A-Z]."""
    if pd.isna(mut):
        return False
    tokens = re.findall(r"[A-Z]\d+[A-Z]", str(mut).strip().upper())
    return len(tokens) == 1


def parse_single_mutation(mut_str) -> tuple:
    """Extract (wt_aa, position, mut_aa) from a mutation string like '(R276A)'."""
    if pd.isna(mut_str):
        return None, None, None
    s = str(mut_str).strip().upper()
    s = s.strip("()[]{} ").replace("\u2192", "").replace("->", "").replace(" ", "")
    match = re.search(r"([A-Z])(\d+)([A-Z])", s)
    if match:
        return match.group(1), int(match.group(2)), match.group(3)
    return None, None, None


def classify_entries(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_wildtype, is_mutant, is_single_point_mutation, wt_aa, position, mut_aa columns."""
    df = df.copy()
    df["is_wildtype"] = df["Mutation"].apply(is_likely_wildtype)
    df["is_mutant"] = df["Mutation"].apply(is_likely_mutant)
    df["is_single_point_mutation"] = df["Mutation"].apply(is_single_point_mutation)
    df[["wt_aa", "position", "mut_aa"]] = df.apply(
        lambda row: pd.Series(parse_single_mutation(row["Mutation"])), axis=1
    )
    return df

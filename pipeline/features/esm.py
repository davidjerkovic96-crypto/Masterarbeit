# Pipeline Step 2c: ESM-2 Embedding Features
"""
ESM-2 embedding features for kcat pair prediction.

Requires precomputed embeddings from scripts/precompute_esm.py.

For each pair this module computes three features:
    esm_delta_mean     -- mean_embed(mut) - mean_embed(wt)  [1280-d numpy array]
    esm_delta_tok      -- tok_embed_at_pos(mut) - tok_embed_at_pos(wt)  [1280-d numpy array]
    esm_cosine_sim     -- cosine similarity between wt and mut mean embeddings  [scalar]

For mut_mut pairs:
    - "wt" = the A mutant (lower-position mutation, reference)
    - "mut" = the B mutant (higher-position mutation, target)
    - delta = embedding(B) - embedding(A), position = B's mutation position
"""

import pathlib
from functools import lru_cache

import numpy as np
import pandas as pd
import torch


REPR_LAYER = 33  # last layer of esm2_t33_650M_UR50D


def _mut_label(wt_aa: str, position: int, mut_aa: str) -> str:
    return f"{wt_aa}{int(position)}{mut_aa}"


def multi_mut_label(muts) -> str:
    """Kanonisches Label fuer eine Mutationsmenge: nach Position sortiert, mit '_'.

        [("D",362,"A"), ("R",276,"K")]  ->  "R276K_D362A"

    Bei k=1 identisch zu _mut_label, bei leerer Menge "WT". Diese Funktion ist die
    EINZIGE Quelle fuer Embedding-Dateinamen -- scripts/precompute_esm.py muss sie
    benutzen, sonst entstehen wieder fehlende Embeddings (CLAUDE.md Fallstrick 2).
    """
    muts = list(muts or [])
    if not muts:
        return "WT"
    return "_".join(_mut_label(w, p, m) for w, p, m in sorted(muts, key=lambda t: t[1]))


@lru_cache(maxsize=None)
def _load_pt(path: str) -> dict:
    """Load a single .pt embedding file (cached)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def _get_mean(emb_dir: pathlib.Path, uniprot: str, mutation_label: str) -> np.ndarray:
    """Return mean embedding (1280,) for a sequence identified by mutation_label."""
    label = f"{uniprot}__{mutation_label}"
    path = emb_dir / f"{label}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Embedding not found: {path}\nRun scripts/precompute_esm.py first.")
    data = _load_pt(str(path))
    return data["mean_representations"][REPR_LAYER].numpy()


def _get_max(emb_dir: pathlib.Path, uniprot: str, mutation_label: str) -> np.ndarray:
    """Return max-pooled embedding (1280,): element-wise max over all token positions."""
    label = f"{uniprot}__{mutation_label}"
    path = emb_dir / f"{label}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Embedding not found: {path}\nRun scripts/precompute_esm.py first.")
    data = _load_pt(str(path))
    return data["representations"][REPR_LAYER].max(dim=0).values.numpy()


def _get_tok_at_pos(
    emb_dir: pathlib.Path, uniprot: str, mutation_label: str, position: int
) -> np.ndarray:
    """Return per-token embedding at mutation position (1-indexed) → shape (1280,)."""
    label = f"{uniprot}__{mutation_label}"
    path = emb_dir / f"{label}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Embedding not found: {path}\nRun scripts/precompute_esm.py first.")
    data = _load_pt(str(path))
    tok = data["representations"][REPR_LAYER]  # (seq_len, 1280)
    idx = position - 1  # convert to 0-indexed
    idx = min(idx, tok.shape[0] - 1)  # guard against truncation at 1022
    return tok[idx].numpy()


def compute_esm_features(pairs_df: pd.DataFrame, emb_dir: str) -> pd.DataFrame:
    """
    Add ESM-2 delta embedding features to pairs_df.

    New columns:
        esm_delta_mean    np.ndarray (1280,)  -- mut_mean - wt_mean
        esm_delta_tok     np.ndarray (1280,)  -- mut_tok_at_pos - wt_tok_at_pos
        esm_cosine_sim    float               -- cosine similarity(wt_mean, mut_mean)

    For wt_mut pairs: wt = wildtype, mut = single-point mutant.
    For mut_mut pairs: wt = mutation_A (reference), mut = mutation_B (target).
                       Position used for delta_tok is B's mutation position.
    """
    emb_dir = pathlib.Path(emb_dir)

    delta_mean_list = []
    delta_tok_list = []
    cosine_sim_list = []
    missing = 0

    for _, row in pairs_df.iterrows():
        uid = row["UniprotID"]
        pair_type = row["pair_type"]

        try:
            if pair_type == "wt_mut":
                wt_label = "WT"
                mut_label = _mut_label(row["wt_aa"], row["position"], row["mut_aa"])
                tok_position = int(row["position"])

                wt_mean = _get_mean(emb_dir, uid, wt_label)
                mut_mean = _get_mean(emb_dir, uid, mut_label)
                wt_tok = _get_tok_at_pos(emb_dir, uid, wt_label, tok_position)
                mut_tok = _get_tok_at_pos(emb_dir, uid, mut_label, tok_position)

            else:  # mut_mut: A = reference, B = target
                a_label = _mut_label(row["wt_aa"], row["position"], row["mut_aa"])
                b_label = _mut_label(row["b_wt_aa"], row["b_position"], row["b_mut_aa"])
                tok_position = int(row["b_position"])  # B's position as the "change" of interest

                wt_mean = _get_mean(emb_dir, uid, a_label)   # "wt" = A
                mut_mean = _get_mean(emb_dir, uid, b_label)   # "mut" = B
                wt_tok = _get_tok_at_pos(emb_dir, uid, a_label, tok_position)
                mut_tok = _get_tok_at_pos(emb_dir, uid, b_label, tok_position)

            delta_mean = mut_mean - wt_mean
            delta_tok = mut_tok - wt_tok
            norm_wt = np.linalg.norm(wt_mean)
            norm_mut = np.linalg.norm(mut_mean)
            cosine_sim = float(np.dot(wt_mean, mut_mean) / (norm_wt * norm_mut + 1e-12))

        except FileNotFoundError:
            missing += 1
            dim = 1280
            delta_mean = np.zeros(dim)
            delta_tok = np.zeros(dim)
            cosine_sim = 0.0

        delta_mean_list.append(delta_mean)
        delta_tok_list.append(delta_tok)
        cosine_sim_list.append(cosine_sim)

    if missing > 0:
        print(f"  WARNING: {missing}/{len(pairs_df)} pairs had missing embeddings → filled with zeros")

    pairs_df = pairs_df.copy()
    pairs_df["esm_delta_mean"] = delta_mean_list
    pairs_df["esm_delta_tok"] = delta_tok_list
    pairs_df["esm_cosine_sim"] = cosine_sim_list

    return pairs_df


def compute_esm_features_multi(
    pairs_df: pd.DataFrame, emb_dir: str, strict: bool = True
) -> pd.DataFrame:
    """ESM-Merkmale fuer Paare von Mutationsmengen (Spalten muts_a / muts_b).

    ESM braucht keine Aggregation ueber Mutationsstellen: eingebettet wird die ganze
    Mutantensequenz. Nur esm_delta_tok haengt an Positionen -- dort wird ueber die
    GEAENDERTEN Positionen SUMMIERT, nicht gemittelt. Begruendung wie bei allen anderen
    Merkmalen: additiv, reihenfolgeunabhaengig, und bei k=1 exakt der heutige Wert.

    strict=True (Standard) laesst bei fehlendem Embedding einen Fehler zu, statt
    stillschweigend Nullvektoren einzufuellen. ESM traegt ~88 % der Feature-Importance;
    Nullvektoren verfaelschen das Ergebnis unbemerkt (CLAUDE.md Fallstrick 2).
    """
    emb_dir = pathlib.Path(emb_dir)
    delta_mean_list, delta_tok_list, cosine_list = [], [], []
    missing, missing_labels = 0, []

    for _, row in pairs_df.iterrows():
        uid = row["UniprotID"]
        muts_a = list(row["muts_a"] or [])
        muts_b = list(row["muts_b"] or [])
        label_a = multi_mut_label(muts_a)
        label_b = multi_mut_label(muts_b)

        sa, sb = set(muts_a), set(muts_b)
        changed = sorted({p for _, p, _ in (sa ^ sb)}) or sorted({p for _, p, _ in sb})

        try:
            mean_a = _get_mean(emb_dir, uid, label_a)
            mean_b = _get_mean(emb_dir, uid, label_b)

            tok_delta = np.zeros_like(mean_a)
            for pos in changed:
                tok_delta += (_get_tok_at_pos(emb_dir, uid, label_b, pos)
                              - _get_tok_at_pos(emb_dir, uid, label_a, pos))

            delta_mean = mean_b - mean_a
            cosine = float(np.dot(mean_a, mean_b)
                           / (np.linalg.norm(mean_a) * np.linalg.norm(mean_b) + 1e-12))
        except (FileNotFoundError, IndexError) as e:
            missing += 1
            if len(missing_labels) < 10:
                missing_labels.append(f"{uid}: {label_a} / {label_b} ({type(e).__name__})")
            delta_mean = np.zeros(1280)
            tok_delta = np.zeros(1280)
            cosine = 0.0

        delta_mean_list.append(delta_mean)
        delta_tok_list.append(tok_delta)
        cosine_list.append(cosine)

    if missing:
        msg = (f"{missing}/{len(pairs_df)} Paare ohne Embedding. Beispiele:\n  "
               + "\n  ".join(missing_labels)
               + "\n  -> scripts/precompute_esm.py erneut laufen lassen.")
        if strict:
            raise FileNotFoundError(msg)
        print(f"  WARNING: {msg}")

    pairs_df = pairs_df.copy()
    pairs_df["esm_delta_mean"] = delta_mean_list
    pairs_df["esm_delta_tok"] = delta_tok_list
    pairs_df["esm_cosine_sim"] = cosine_list
    return pairs_df


def compute_esm_max_features(pairs_df: pd.DataFrame, emb_dir: str) -> pd.DataFrame:
    """
    Like compute_esm_features() but uses max-pooling instead of mean-pooling.

    New columns:
        esm_delta_max     np.ndarray (1280,)  -- max_pool(mut) - max_pool(wt)
        esm_delta_tok     np.ndarray (1280,)  -- (same as compute_esm_features)
        esm_cosine_sim    float               -- cosine similarity(wt_mean, mut_mean)
    """
    emb_dir = pathlib.Path(emb_dir)

    delta_max_list = []
    delta_tok_list = []
    cosine_sim_list = []
    missing = 0

    for _, row in pairs_df.iterrows():
        uid = row["UniprotID"]
        pair_type = row["pair_type"]

        try:
            if pair_type == "wt_mut":
                wt_label = "WT"
                mut_label = _mut_label(row["wt_aa"], row["position"], row["mut_aa"])
                tok_position = int(row["position"])
            else:
                wt_label = _mut_label(row["wt_aa"], row["position"], row["mut_aa"])
                mut_label = _mut_label(row["b_wt_aa"], row["b_position"], row["b_mut_aa"])
                tok_position = int(row["b_position"])

            wt_max  = _get_max(emb_dir, uid, wt_label)
            mut_max = _get_max(emb_dir, uid, mut_label)
            wt_tok  = _get_tok_at_pos(emb_dir, uid, wt_label, tok_position)
            mut_tok = _get_tok_at_pos(emb_dir, uid, mut_label, tok_position)
            # cosine sim still uses mean embeddings for consistency
            wt_mean  = _get_mean(emb_dir, uid, wt_label)
            mut_mean = _get_mean(emb_dir, uid, mut_label)
            norm_wt  = np.linalg.norm(wt_mean)
            norm_mut = np.linalg.norm(mut_mean)
            cosine_sim = float(np.dot(wt_mean, mut_mean) / (norm_wt * norm_mut + 1e-12))

            delta_max = mut_max - wt_max
            delta_tok = mut_tok - wt_tok

        except FileNotFoundError:
            missing += 1
            dim = 1280
            delta_max  = np.zeros(dim)
            delta_tok  = np.zeros(dim)
            cosine_sim = 0.0

        delta_max_list.append(delta_max)
        delta_tok_list.append(delta_tok)
        cosine_sim_list.append(cosine_sim)

    if missing > 0:
        print(f"  WARNING: {missing}/{len(pairs_df)} pairs had missing embeddings → filled with zeros")

    pairs_df = pairs_df.copy()
    pairs_df["esm_delta_max"] = delta_max_list
    pairs_df["esm_delta_tok"] = delta_tok_list
    pairs_df["esm_cosine_sim"] = cosine_sim_list

    return pairs_df


def expand_esm_columns(pairs_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Expand the 1280-d array columns into individual scalar columns for model training.

    Returns:
        expanded_df: DataFrame with esm_delta_mean_0..1279, esm_delta_tok_0..1279,
                     esm_cosine_sim columns replacing the array columns
        esm_feature_cols: list of all expanded ESM column names (in order)
    """
    mean_mat = np.stack(pairs_df["esm_delta_mean"].values)  # (N, 1280)
    tok_mat = np.stack(pairs_df["esm_delta_tok"].values)    # (N, 1280)

    mean_cols = [f"esm_delta_mean_{i}" for i in range(mean_mat.shape[1])]
    tok_cols = [f"esm_delta_tok_{i}" for i in range(tok_mat.shape[1])]

    mean_df = pd.DataFrame(mean_mat, index=pairs_df.index, columns=mean_cols)
    tok_df = pd.DataFrame(tok_mat, index=pairs_df.index, columns=tok_cols)

    result = pairs_df.drop(columns=["esm_delta_mean", "esm_delta_tok"]).copy()
    result = pd.concat([result, mean_df, tok_df], axis=1)

    esm_feature_cols = mean_cols + tok_cols + ["esm_cosine_sim"]
    return result, esm_feature_cols

"""
One-time script: extract ESM-2 embeddings for all unique sequences in the dataset.

Run from the repo root (E:/Masterarbeit):
    conda activate AI
    python scripts/precompute_esm.py --model models/weights/esm2_t33_650M_UR50D.pt

Output:
    data/esm_embeddings/{label}.pt   -- per-sequence .pt files
    data/esm_manifest.json           -- sequence label -> metadata

Sequence labels:
    {UniprotID}__WT          for wildtype sequences
    {UniprotID}__A123G       for mutant sequences (wt_aa + position + mut_aa)

Each .pt file contains:
    {
        "label": str,
        "mean_representations": {33: tensor(1280,)},   # mean over all tokens
        "representations": {33: tensor(seq_len, 1280)}, # per-token
    }
"""

import argparse
import json
import pathlib
import sys

import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from pipeline.config import CONFIG
from pipeline.data import load_dataset, parse_and_validate_kcat
from pipeline.features.classification import classify_entries
from pipeline.features.numbering import infer_position_offsets, apply_position_offsets
from pipeline.features.multimut import classify_multimut, apply_offsets_to_muts, MAX_K
from pipeline.features.esm import multi_mut_label


# ── helpers ──────────────────────────────────────────────────────────────────

def apply_mutation(sequence: str, position: int, mut_aa: str) -> str:
    """Apply a single point mutation (1-indexed position) to a sequence."""
    idx = position - 1
    if idx < 0 or idx >= len(sequence):
        raise ValueError(f"Position {position} out of range for sequence of length {len(sequence)}")
    return sequence[:idx] + mut_aa + sequence[idx + 1:]


def collect_unique_sequences(df: pd.DataFrame) -> dict:
    """
    Return dict: label -> sequence string.

    Labels:
        {UniprotID}__WT        -- wildtype sequence
        {UniprotID}__A123G     -- reconstructed mutant sequence
    """
    sequences = {}
    skipped = 0

    # First, collect all WT sequences indexed by UniprotID
    wt_sequences = {}
    for _, row in df[df["is_wildtype"]].iterrows():
        seq = row["Sequence"]
        if pd.isna(seq) or not isinstance(seq, str) or len(seq) < 5:
            continue
        uid = row["UniprotID"]
        # If multiple WT rows for same UniprotID, take the longest (most complete)
        if uid not in wt_sequences or len(seq) > len(wt_sequences[uid]):
            wt_sequences[uid] = seq

    # Add WT labels
    for uid, seq in wt_sequences.items():
        sequences[f"{uid}__WT"] = seq

    # Reconstruct and add mutant sequences — for mutation SETS (k = 1..MAX_K).
    # Labels kommen aus multi_mut_label, derselben Funktion, die pipeline/features/esm.py
    # beim Lesen benutzt. Jede Abweichung hier erzeugt stillschweigend Nullvektoren
    # (CLAUDE.md Fallstrick 2).
    mutants = df[(~df["is_wildtype"]) & df["n_mut"].between(1, MAX_K)
                 & df["multimut_reject"].isna()]
    multi_count = 0
    for _, row in mutants.iterrows():
        uid = row["UniprotID"]
        muts = list(row["muts"] or [])
        if not muts or uid not in wt_sequences:
            skipped += 1
            continue

        mut_label = f"{uid}__{multi_mut_label(muts)}"
        if mut_label in sequences:
            continue

        wt_seq = wt_sequences[uid]
        try:
            mut_seq = wt_seq
            for _, pos, mut_aa in muts:
                mut_seq = apply_mutation(mut_seq, int(pos), mut_aa)
        except ValueError:
            skipped += 1
            continue

        sequences[mut_label] = mut_seq
        if len(muts) > 1:
            multi_count += 1

    print(f"Collected {len(sequences)} unique sequences ({len(wt_sequences)} WT, "
          f"{len(sequences) - len(wt_sequences)} mutants, davon {multi_count} "
          f"Mehrfachmutanten, {skipped} skipped)")
    return sequences


def write_fasta(sequences: dict, fasta_path: pathlib.Path) -> None:
    fasta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(fasta_path, "w") as f:
        for label, seq in sequences.items():
            f.write(f">{label}\n{seq}\n")
    print(f"Wrote {len(sequences)} sequences to {fasta_path}")


# ── extraction (adapted from playground/extract.py) ──────────────────────────

def extract_embeddings(
    model_path: pathlib.Path,
    fasta_path: pathlib.Path,
    output_dir: pathlib.Path,
    repr_layer: int = 33,
    toks_per_batch: int = 2048,
    truncate: bool = True,
    nogpu: bool = False,
) -> None:
    from esm import FastaBatchedDataset, pretrained

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {model_path} ...")
    model, alphabet = pretrained.load_model_and_alphabet_local(str(model_path))
    model.eval()

    use_gpu = torch.cuda.is_available() and not nogpu
    if use_gpu:
        model = model.cuda()
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Running on CPU")

    dataset = FastaBatchedDataset.from_file(fasta_path)
    batches = dataset.get_batch_indices(toks_per_batch, extra_toks_per_seq=1)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=alphabet.get_batch_converter(),
        batch_sampler=batches,
    )
    print(f"Processing {len(dataset)} sequences in {len(batches)} batches ...")

    layer_idx = (repr_layer + model.num_layers + 1) % (model.num_layers + 1)

    already_done = {p.stem for p in output_dir.glob("*.pt")}
    print(f"  {len(already_done)} embeddings already cached — will skip those")

    with torch.no_grad():
        for batch_idx, (labels, strs, toks) in enumerate(data_loader):
            # skip batch if all labels already computed
            if all(label in already_done for label in labels):
                continue

            print(f"  Batch {batch_idx + 1}/{len(batches)} ({len(labels)} seqs)")

            if use_gpu:
                toks = toks.to(device="cuda", non_blocking=True)
            if truncate:
                toks = toks[:, :1022]

            out = model(toks, repr_layers=[layer_idx], return_contacts=False)
            representations = out["representations"][layer_idx].to("cpu")

            for i, label in enumerate(labels):
                if label in already_done:
                    continue
                seq_len = len(strs[i])
                tok_repr = representations[i, 1: seq_len + 1].clone()  # (seq_len, 1280)
                mean_repr = tok_repr.mean(0).clone()                   # (1280,)

                result = {
                    "label": label,
                    "mean_representations": {repr_layer: mean_repr},
                    "representations": {repr_layer: tok_repr},
                }
                out_path = output_dir / f"{label}.pt"
                torch.save(result, out_path)

    print(f"Done. Embeddings saved to {output_dir}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Precompute ESM-2 embeddings for kcat dataset")
    parser.add_argument(
        "--model",
        type=pathlib.Path,
        default=pathlib.Path("models/weights/esm2_t33_650M_UR50D.pt"),
        help="Path to local ESM-2 .pt model file",
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=pathlib.Path("data/df_kcat_final.pkl"),
    )
    parser.add_argument(
        "--fasta-out",
        type=pathlib.Path,
        default=pathlib.Path("data/esm_sequences.fasta"),
    )
    parser.add_argument(
        "--emb-out",
        type=pathlib.Path,
        default=pathlib.Path("data/esm_embeddings"),
    )
    parser.add_argument("--repr-layer", type=int, default=33)
    parser.add_argument("--toks-per-batch", type=int, default=2048)
    parser.add_argument("--nogpu", action="store_true")
    args = parser.parse_args()

    root = pathlib.Path(__file__).parent.parent
    model_path = root / args.model
    data_path = root / args.data
    fasta_path = root / args.fasta_out
    emb_dir = root / args.emb_out
    manifest_path = root / "data/esm_manifest.json"

    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Download it first:")
        print("  python -c \"import torch; torch.hub.download_url_to_file(")
        print("      'https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt',")
        print(f"      '{model_path}', progress=True)\"")
        sys.exit(1)

    # 1. Load + classify dataset
    print("Loading dataset ...")
    df = load_dataset(str(data_path))
    df = parse_and_validate_kcat(df)
    df = classify_entries(df)

    # Offsets EINMAL schaetzen und auf beides anwenden: die Einzelmutations-Spalte
    # `position` und die Mutationsmengen `muts`. Wuerde man erst correct_numbering()
    # laufen lassen und danach neu schaetzen, faende die zweite Schaetzung nur noch
    # Nullen -- die Mengen blieben unkorrigiert und die Labels falsch.
    offsets = {}
    if CONFIG.get("correct_numbering"):
        offsets = infer_position_offsets(df)
    df = apply_position_offsets(df, offsets)

    # Mutationsmengen (k = 1..4) ergaenzen, mit denselben Offsets je Stelle
    df = classify_multimut(df, max_k=MAX_K)
    df = apply_offsets_to_muts(df, offsets)

    # 2. Collect unique sequences
    sequences = collect_unique_sequences(df)

    # 3. Save manifest (label -> metadata for lookup later)
    manifest = {
        label: {
            "uniprot_id": label.split("__")[0],
            "type": "WT" if label.endswith("__WT") else "mutant",
            "mutation": label.split("__")[1],
        }
        for label in sequences
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest to {manifest_path}")

    # 4. Write FASTA
    write_fasta(sequences, fasta_path)

    # 5. Extract embeddings
    extract_embeddings(
        model_path=model_path,
        fasta_path=fasta_path,
        output_dir=emb_dir,
        repr_layer=args.repr_layer,
        toks_per_batch=args.toks_per_batch,
        truncate=True,
        nogpu=args.nogpu,
    )


if __name__ == "__main__":
    main()

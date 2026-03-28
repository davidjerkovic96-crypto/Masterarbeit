"""
Precompute per-residue relative SASA from AlphaFold2 structures using biotite.

For each UniProt ID with a downloaded structure, computes the Shrake-Rupley
solvent accessible surface area per residue and saves a JSON with:
    {position (1-indexed): relative_sasa (0.0 - 1.0)}

Relative SASA is normalized by the maximum ASA for each amino acid type
(Tien et al. 2013 extended values), giving 0 = fully buried, 1 = fully exposed.

Output: data/sasa/{UniprotID}.json

Usage (from E:/Masterarbeit):
    python scripts/precompute_sasa.py
    python scripts/precompute_sasa.py --workers 8
"""

import argparse
import json
import pathlib
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT        = pathlib.Path(__file__).parent.parent
STRUCT_DIR  = ROOT / "data" / "alphafold_structures"
SASA_DIR    = ROOT / "data" / "sasa"

# Maximum ASA per amino acid (Tien et al. 2013, extended scale)
MAX_ASA = {
    "ALA": 121.0, "ARG": 265.0, "ASN": 187.0, "ASP": 187.0,
    "CYS": 148.0, "GLN": 214.0, "GLU": 214.0, "GLY":  97.0,
    "HIS": 216.0, "ILE": 195.0, "LEU": 191.0, "LYS": 230.0,
    "MET": 203.0, "PHE": 228.0, "PRO": 154.0, "SER": 143.0,
    "THR": 163.0, "TRP": 264.0, "TYR": 255.0, "VAL": 165.0,
}


def compute_sasa_for_uniprot(uid: str) -> tuple[str, dict | None, str]:
    """
    Compute per-residue relative SASA for one protein.
    Returns (uid, {pos: rel_sasa}, error_msg).
    """
    pdb_path = STRUCT_DIR / f"{uid}.pdb"
    if not pdb_path.exists():
        return uid, None, "no_structure"

    try:
        import biotite.structure.io.pdb as pdb_io
        import biotite.structure as struc

        pdb_file = pdb_io.PDBFile.read(str(pdb_path))
        structure = pdb_file.get_structure(model=1, include_bonds=False)

        # Keep only ATOM records (no HETATM), only standard amino acids
        structure = structure[struc.filter_amino_acids(structure)]
        if len(structure) == 0:
            return uid, None, "no_amino_acids"

        # Shrake-Rupley SASA per atom
        atom_sasa = struc.sasa(structure, vdw_radii="ProtOr", point_number=100)

        # Sum per residue and normalize
        res_ids    = structure.res_id      # 1-indexed residue numbers
        res_names  = structure.res_name    # 3-letter codes

        result = {}
        unique_res = np.unique(res_ids)
        for res_id in unique_res:
            mask      = res_ids == res_id
            abs_sasa  = float(np.sum(atom_sasa[mask]))
            res_name  = res_names[mask][0]
            max_asa   = MAX_ASA.get(res_name, 200.0)  # fallback for non-standard
            rel_sasa  = min(abs_sasa / max_asa, 1.0)
            result[int(res_id)] = round(rel_sasa, 4)

        return uid, result, "ok"

    except Exception as e:
        return uid, None, f"error: {e}"


def main():
    parser = argparse.ArgumentParser(description="Precompute SASA from AlphaFold structures")
    parser.add_argument("--workers",       type=int, default=4,
                        help="Parallel workers (default: 4; SASA is CPU-bound)")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip already-computed SASA files")
    args = parser.parse_args()

    SASA_DIR.mkdir(parents=True, exist_ok=True)

    # Get all UniProt IDs that have a structure
    pdb_files = list(STRUCT_DIR.glob("*.pdb"))
    uniprots  = [p.stem for p in pdb_files]
    print(f"Structures available  : {len(uniprots)}")

    if args.skip_existing:
        uniprots = [uid for uid in uniprots
                    if not (SASA_DIR / f"{uid}.json").exists()]
    print(f"To compute            : {len(uniprots)}")

    if not uniprots:
        print("Nothing to do.")
        return

    stats = {"ok": 0, "no_structure": 0, "error": 0}

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(compute_sasa_for_uniprot, uid): uid
                   for uid in uniprots}
        for i, future in enumerate(as_completed(futures), 1):
            uid, result, status = future.result()
            if status == "ok":
                stats["ok"] += 1
                out = SASA_DIR / f"{uid}.json"
                with open(out, "w") as f:
                    json.dump(result, f)
            elif status == "no_structure":
                stats["no_structure"] += 1
            else:
                stats["error"] += 1
                if stats["error"] <= 10:
                    print(f"  WARN {uid}: {status}")

            if i % 100 == 0 or i == len(uniprots):
                print(f"  [{i:>4}/{len(uniprots)}]  ok={stats['ok']}  error={stats['error']}")

    print(f"\n{'='*50}")
    print(f"Computed : {stats['ok']}")
    print(f"Errors   : {stats['error']}")
    print(f"Total    : {len(list(SASA_DIR.glob('*.json')))}/{len(pdb_files)} structures")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

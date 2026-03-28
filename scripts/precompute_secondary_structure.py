"""
Precompute per-residue secondary structure from AlphaFold2 structures using biotite.

Uses biotite's annotate_sse (simplified DSSP-like assignment):
    'a' = alpha-helix
    'b' = beta-sheet (strand)
    'c' = coil / loop

Output: data/secondary_structure/{UniprotID}.json -> {position: 'a'|'b'|'c'}

Usage (from E:/Masterarbeit):
    python scripts/precompute_secondary_structure.py
"""

import json
import pathlib
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT       = pathlib.Path(__file__).parent.parent
STRUCT_DIR = ROOT / "data" / "alphafold_structures"
SS_DIR     = ROOT / "data" / "secondary_structure"


def extract_ss(uid: str) -> tuple[str, dict | None, str]:
    pdb_path = STRUCT_DIR / f"{uid}.pdb"
    if not pdb_path.exists():
        return uid, None, "no_structure"

    try:
        import biotite.structure.io.pdb as pdb_io
        import biotite.structure as struc
        import numpy as np  # noqa: F811

        pdb_file  = pdb_io.PDBFile.read(str(pdb_path))
        structure = pdb_file.get_structure(model=1, include_bonds=False)
        structure = structure[struc.filter_amino_acids(structure)]
        if len(structure) == 0:
            return uid, None, "no_amino_acids"

        sse        = struc.annotate_sse(structure)   # per-residue array
        unique_ids = np.unique(structure.res_id)      # sorted unique residue IDs

        result = {int(res_id): ss for res_id, ss in zip(unique_ids, sse)}

        return uid, result, "ok"

    except Exception as e:
        return uid, None, f"error: {e}"


def main():
    SS_DIR.mkdir(parents=True, exist_ok=True)

    pdb_files = list(STRUCT_DIR.glob("*.pdb"))
    uniprots  = [p.stem for p in pdb_files
                 if not (SS_DIR / f"{p.stem}.json").exists()]

    print(f"Structures available : {len(pdb_files)}")
    print(f"To compute           : {len(uniprots)}")

    if not uniprots:
        print("Nothing to do.")
        return

    stats = {"ok": 0, "error": 0}

    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {executor.submit(extract_ss, uid): uid for uid in uniprots}
        for i, future in enumerate(as_completed(futures), 1):
            uid, result, status = future.result()
            if status == "ok":
                stats["ok"] += 1
                with open(SS_DIR / f"{uid}.json", "w") as f:
                    json.dump(result, f)
            else:
                stats["error"] += 1
                if stats["error"] <= 5:
                    print(f"  WARN {uid}: {status}")

            if i % 200 == 0 or i == len(uniprots):
                print(f"  [{i:>4}/{len(uniprots)}]  ok={stats['ok']}  error={stats['error']}")

    print(f"\n{'='*50}")
    print(f"Computed : {stats['ok']}")
    print(f"Errors   : {stats['error']}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

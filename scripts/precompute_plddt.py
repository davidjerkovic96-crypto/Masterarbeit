"""
Precompute per-residue pLDDT scores from AlphaFold2 structures.

AlphaFold stores pLDDT (predicted local distance difference test, 0-100) in the
B-factor column of the PDB file. Higher = more confident / well-structured.

Interpretation:
    > 90  : very high confidence (well-structured)
    70-90 : confident
    50-70 : low confidence (may be disordered)
    < 50  : very low confidence (likely intrinsically disordered)

Output: data/plddt/{UniprotID}.json  ->  {position (1-indexed): plddt (float)}

Usage (from E:/Masterarbeit):
    python scripts/precompute_plddt.py
"""

import json
import pathlib
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT       = pathlib.Path(__file__).parent.parent
STRUCT_DIR = ROOT / "data" / "alphafold_structures"
PLDDT_DIR  = ROOT / "data" / "plddt"


def extract_plddt(uid: str) -> tuple[str, dict | None, str]:
    """Extract per-residue pLDDT from the Calpha B-factor of an AlphaFold PDB."""
    pdb_path = STRUCT_DIR / f"{uid}.pdb"
    if not pdb_path.exists():
        return uid, None, "no_structure"

    try:
        result = {}
        with open(pdb_path) as f:
            for line in f:
                if not line.startswith("ATOM"):
                    continue
                atom_name = line[12:16].strip()
                if atom_name != "CA":
                    continue
                res_id  = int(line[22:26].strip())
                plddt   = float(line[60:66].strip())
                result[res_id] = round(plddt, 2)
        if not result:
            return uid, None, "no_ca_atoms"
        return uid, result, "ok"
    except Exception as e:
        return uid, None, f"error: {e}"


def main():
    PLDDT_DIR.mkdir(parents=True, exist_ok=True)

    pdb_files = list(STRUCT_DIR.glob("*.pdb"))
    uniprots  = [p.stem for p in pdb_files
                 if not (PLDDT_DIR / f"{p.stem}.json").exists()]

    print(f"Structures available : {len(pdb_files)}")
    print(f"To compute           : {len(uniprots)}")

    if not uniprots:
        print("Nothing to do.")
        return

    stats = {"ok": 0, "error": 0}

    # IO-bound (reading files), threads are fine
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {executor.submit(extract_plddt, uid): uid for uid in uniprots}
        for i, future in enumerate(as_completed(futures), 1):
            uid, result, status = future.result()
            if status == "ok":
                stats["ok"] += 1
                with open(PLDDT_DIR / f"{uid}.json", "w") as f:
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

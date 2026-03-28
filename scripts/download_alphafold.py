"""
Download AlphaFold2 structure files for all UniProt IDs in the dataset.

Structures are saved to data/alphafold_structures/ as {UniprotID}.pdb

AlphaFold DB API:
    https://alphafold.ebi.ac.uk/files/AF-{UNIPROT_ID}-F1-model_v4.pdb

Usage (from E:/Masterarbeit):
    python scripts/download_alphafold.py
    python scripts/download_alphafold.py --workers 8   # parallel downloads
    python scripts/download_alphafold.py --skip-existing False  # re-download all
"""

import argparse
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT      = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "df_kcat_final.pkl"
OUT_DIR   = ROOT / "data" / "alphafold_structures"

ALPHAFOLD_API  = "https://alphafold.ebi.ac.uk/api/prediction/{uid}"
TIMEOUT        = 30   # seconds per request
RETRY_WAIT     = 2    # seconds between retries
MAX_RETRIES    = 3


def get_unique_uniprots() -> list[str]:
    with open(DATA_PATH, "rb") as f:
        import pickle
        df = pickle.load(f)
    return sorted(df["UniprotID"].unique().tolist())


def download_one(uid: str, out_dir: Path, skip_existing: bool) -> tuple[str, str]:
    """Download a single AlphaFold structure. Returns (uid, status)."""
    out_path = out_dir / f"{uid}.pdb"

    if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
        return uid, "skipped"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Step 1: get the actual pdb URL from the API (version-agnostic)
            api_r = requests.get(ALPHAFOLD_API.format(uid=uid), timeout=TIMEOUT)
            if api_r.status_code == 404:
                return uid, "not_found"
            if api_r.status_code != 200:
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_WAIT)
                    continue
                return uid, f"api_error_{api_r.status_code}"

            pdb_url = api_r.json()[0]["pdbUrl"]

            # Step 2: download the pdb file
            pdb_r = requests.get(pdb_url, timeout=TIMEOUT)
            if pdb_r.status_code == 200:
                out_path.write_bytes(pdb_r.content)
                return uid, "ok"
            else:
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_WAIT)
        except requests.RequestException as e:
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_WAIT)
            else:
                return uid, f"error: {e}"

    return uid, f"failed after {MAX_RETRIES} attempts"


def main():
    parser = argparse.ArgumentParser(description="Download AlphaFold2 structures")
    parser.add_argument("--workers",       type=int,  default=8,
                        help="Parallel download threads (default: 8)")
    parser.add_argument("--skip-existing", type=lambda x: x.lower() != "false",
                        default=True,
                        help="Skip already-downloaded files (default: True)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    uniprots = get_unique_uniprots()
    print(f"UniProt IDs in dataset : {len(uniprots)}")
    print(f"Output directory       : {OUT_DIR}")
    print(f"Parallel workers       : {args.workers}")
    print(f"Skip existing          : {args.skip_existing}\n")

    already = sum(1 for uid in uniprots if (OUT_DIR / f"{uid}.pdb").exists())
    print(f"Already downloaded     : {already}/{len(uniprots)}")
    todo = [uid for uid in uniprots
            if not args.skip_existing or not (OUT_DIR / f"{uid}.pdb").exists()]
    print(f"To download            : {len(todo)}\n")

    if not todo:
        print("Nothing to do.")
        return

    stats = {"ok": 0, "skipped": 0, "not_found": 0, "error": 0}
    not_found = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_one, uid, OUT_DIR, args.skip_existing): uid
                   for uid in todo}
        for i, future in enumerate(as_completed(futures), 1):
            uid, status = future.result()
            if status == "ok":
                stats["ok"] += 1
            elif status == "skipped":
                stats["skipped"] += 1
            elif status == "not_found":
                stats["not_found"] += 1
                not_found.append(uid)
            else:
                stats["error"] += 1
                print(f"  WARN {uid}: {status}")

            if i % 50 == 0 or i == len(todo):
                print(f"  [{i:>4}/{len(todo)}]  ok={stats['ok']}  "
                      f"not_found={stats['not_found']}  error={stats['error']}")

    total_downloaded = sum(1 for uid in uniprots if (OUT_DIR / f"{uid}.pdb").exists())
    print(f"\n{'='*50}")
    print(f"Downloaded   : {stats['ok']}")
    print(f"Not in AF DB : {stats['not_found']}  ({len(not_found)/len(uniprots)*100:.1f}%)")
    print(f"Errors       : {stats['error']}")
    print(f"Total on disk: {total_downloaded}/{len(uniprots)}")

    if not_found:
        missing_path = ROOT / "data" / "alphafold_not_found.txt"
        missing_path.write_text("\n".join(not_found))
        print(f"Not-found IDs saved to {missing_path}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

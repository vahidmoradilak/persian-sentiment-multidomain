# -*- coding: utf-8 -*-
"""Download the three public Persian sentiment corpora used by the benchmark.

The raw corpora are **not** committed to this repository (see DATA.md for the
licensing note).  This script fetches them from their original public sources,
checks the SHA-256 of every download, and converts the Digikala Excel file to
``data_raw/digikala_odmp.csv`` so that ``build_unified_dataset.py`` can run.

Usage
-----
    python src/download_data.py           # download what is missing / outdated
    python src/download_data.py --force   # re-download everything

Notes
-----
* The Digikala source is an Excel file.  The conversion keeps the integer
  columns ``id``, ``product_id`` and ``user_id`` formatted with thousands
  separators (as in the CSV used for the reported results) and writes the
  file with a UTF-8 BOM, so that ``build_unified_dataset.py`` reproduces the
  released ``unified.csv`` byte-for-byte (SHA-256
  ``9acdebfe7c6d084fe5ee0e586c4423ffcf67e2e7046b68f6cdd2e890e9f67718``).
* Requires ``pandas`` and ``xlrd`` (for the ``.xls`` file).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"

# name -> (url, expected sha256, source repository)
SOURCES = {
    "snappfood_raw.csv": (
        "https://raw.githubusercontent.com/parvvaresh/SnappFood/main/data/Snappfood.csv",
        "f595b5af808a195f8b53b196066b56e07716ba679fb6603865edd30ca40ae88b",
        "https://github.com/parvvaresh/SnappFood",
    ),
    "deepsentipers_original.csv": (
        "https://raw.githubusercontent.com/JoyeBright/DeepSentiPers/master/Dataset/original.csv",
        "d67a3bacb40cba031056d2a59e6c20643e1e38c07d70886464e609e3137b8d8f",
        "https://github.com/JoyeBright/DeepSentiPers",
    ),
    "digikala_odmp.xls": (
        "https://raw.githubusercontent.com/Arminkhayati/Digikala-comments-sentiment-analysis/main/data.xls",
        "a02ca630d6368c2b383571dc69bc043ede3918201f75e5df08f29eb478a2e92c",
        "https://github.com/Arminkhayati/Digikala-comments-sentiment-analysis",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, url: str, expected: str, force: bool) -> Path:
    dest = RAW / name
    if dest.exists() and not force and sha256(dest) == expected:
        print(f"[skip] {name} already present and checksum matches")
        return dest
    print(f"[get ] {name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "persian-sentiment-multidomain/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = sha256(tmp)
    if got != expected:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"checksum mismatch for {name}: expected {expected}, got {got}. "
            "The upstream file may have changed."
        )
    tmp.replace(dest)
    print(f"[ ok ] {name} ({dest.stat().st_size:,} bytes, sha256 verified)")
    return dest


def convert_digikala(xls_path: Path, csv_path: Path, force: bool) -> Path:
    """Convert the Digikala .xls export to the CSV layout used by the pipeline."""
    if csv_path.exists() and not force:
        print(f"[skip] {csv_path.name} already present")
        return csv_path
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        raise SystemExit("pandas is required: pip install -r requirements.txt")
    try:
        df = pd.read_excel(xls_path, engine="xlrd")
    except ImportError:  # pragma: no cover
        raise SystemExit("xlrd is required to read the Digikala .xls file: pip install xlrd")
    out = df.copy()
    # keep the thousands-separator formatting of the CSV used for the results;
    # this matters because `split_group` is derived from the string `user_id`
    for col in ("id", "product_id", "user_id"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{int(v):,}" if pd.notna(v) else v)
    if "label" in out.columns:
        out["label"] = out["label"].map(lambda v: int(v) if pd.notna(v) else "")
    out.to_csv(csv_path, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    print(f"[ ok ] {csv_path.name} ({len(out):,} rows, {csv_path.stat().st_size:,} bytes)")
    return csv_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download and re-convert even if files exist")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, expected, _repo) in SOURCES.items():
        paths[name] = download(name, url, expected, args.force)
    convert_digikala(paths["digikala_odmp.xls"], RAW / "digikala_odmp.csv", args.force)

    print("\nRaw data ready in", RAW)
    print("Next: python src/inspect_data.py && python src/build_unified_dataset.py")
    print("Expected SHA-256 of data_processed/unified.csv after the build:")
    print("  9acdebfe7c6d084fe5ee0e586c4423ffcf67e2e7046b68f6cdd2e890e9f67718")


if __name__ == "__main__":
    main()

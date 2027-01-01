"""Build the unified, leakage-audited Persian sentiment corpus.

Sources
-------
digikala      : Digikala ODMP export (label 0/1/2 already {neg, neu, pos})
snappfood     : SnappFood comments (SAD/HAPPY -> {neg, pos})
deepsentipers : DeepSentiPers original corpus (-2..2 -> {neg, neu, pos})

Outputs (data_processed/)
----------------------------------
unified.csv                 : domain, label, label5 (fine grade), text, split_group
unified_stats.json          : per-domain counts + duplicate report
near_duplicates.csv         : pairs flagged by min-hash LSH (for the audit)
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess_common import PersianPreprocessor, PreprocessConfig

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"
PROC.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# unified label space
# ---------------------------------------------------------------------------
LABELS = {0: "negative", 1: "neutral", 2: "positive"}
DEEP5 = {-2: "furious", -1: "angry", 0: "neutral", 1: "happy", 2: "delighted"}


def load_domains(cfg: PreprocessConfig) -> pd.DataFrame:
    pre = PersianPreprocessor(cfg)
    frames = []

    # --- Digikala -------------------------------------------------------
    dk = pd.read_csv(RAW / "digikala_odmp.csv")
    dk = dk[dk["comment"].notna() & dk["label"].notna()].copy()
    dk["label"] = dk["label"].astype(int)
    dk["domain"] = "digikala"
    dk["text"] = dk["comment"]
    dk["label5"] = dk["label"]  # same 3-way grade in this export
    dk["split_group"] = "u" + dk.groupby("user_id").ngroup().astype(str)
    frames.append(dk[["domain", "label", "label5", "text", "split_group"]])

    # --- SnappFood ------------------------------------------------------
    sf = pd.read_csv(RAW / "snappfood_raw.csv")
    sf = sf[sf["comment"].notna()].copy()
    sf["label"] = sf["label"].map({"SAD": 0, "HAPPY": 2})
    sf["domain"] = "snappfood"
    sf["text"] = sf["comment"]
    sf["label5"] = sf["label"]
    sf["split_group"] = "x" + pd.Series(np.arange(len(sf))).astype(str)
    frames.append(sf[["domain", "label", "label5", "text", "split_group"]])

    # --- DeepSentiPers --------------------------------------------------
    ds = pd.read_csv(RAW / "deepsentipers_original.csv")
    ds.columns = ["text", "label"]
    ds = ds[ds["text"].notna()].copy()
    ds["label"] = ds["label"].astype(int)
    ds["domain"] = "deepsentipers"
    ds["label5"] = ds["label"]
    ds["label"] = ds["label"].map({-2: 0, -1: 0, 0: 1, 1: 2, 2: 2})
    ds["split_group"] = "x" + pd.Series(np.arange(len(ds))).astype(str)
    frames.append(ds[["domain", "label", "label5", "text", "split_group"]])

    df = pd.concat(frames, ignore_index=True)
    df["text"] = [pre.clean(t) for t in df["text"].astype(str)]
    df = df[df["text"].str.split().str.len() >= cfg.min_len]
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# min-hash LSH near-duplicate audit
# ---------------------------------------------------------------------------
def shingles(text: str, k: int = 5) -> np.ndarray:
    if len(text) < k:
        return np.array([hash(text) & 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    return np.array(
        [int(hashlib.blake2b(text[i : i + k].encode("utf-8")).hexdigest()[:16], 16)
         for i in range(len(text) - k + 1)],
        dtype=np.uint64,
    )


def minhash_signature(rows, num_perm: int = 128) -> np.ndarray:
    a = np.array(
        [int.from_bytes(hashlib.blake2b(str(i).encode(), digest_size=8).digest(), "little")
         for i in range(num_perm)], dtype=np.uint64)
    b = np.array(
        [int.from_bytes(hashlib.blake2b(str(i + 1000).encode(), digest_size=8).digest(), "little")
         for i in range(num_perm)], dtype=np.uint64)
    mersenne = np.uint64((1 << 61) - 1)
    sig = np.full(num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
    for r in rows:
        sig = np.minimum(sig, (a * r + b) % mersenne)
    return sig


def near_duplicate_pairs(df: pd.DataFrame, bands: int = 16, rows: int = 8) -> pd.DataFrame:
    """Band LSH; pairs sharing a full band are candidate duplicates."""
    sigs = []
    for t in df["text"]:
        sigs.append(minhash_signature(shingles(t)))
    S = np.stack(sigs)  # (n, num_perm)

    buckets = defaultdict(list)
    for i in range(len(S)):
        for b_ in range(bands):
            key = (b_, S[i, b_ * rows : (b_ + 1) * rows].tobytes())
            buckets[key].append(i)

    pairs = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                a, b_ = sorted((members[x], members[y]))
                pairs.add((a, b_))
    return pd.DataFrame(sorted(pairs), columns=["i", "j"])


def main() -> None:
    cfg = PreprocessConfig()
    df = load_domains(cfg)

    # exact duplicates (identical texts, regardless of label)
    df["_hash"] = [hashlib.blake2b(t.encode("utf-8")).hexdigest() for t in df["text"]]
    exact_dups = int(df.duplicated(subset=["_hash"]).sum())

    # label conflicts among identical texts (kept for the paper's discussion)
    conflicts = (
        df.groupby("_hash")["label"].nunique().gt(1).sum()
    )

    dup_pairs = near_duplicate_pairs(df)
    dup_pairs.to_csv(PROC / "near_duplicates.csv", index=False)

    stats = {
        "config": cfg.as_dict(),
        "total": len(df),
        "exact_duplicates": exact_dups,
        "label_conflicting_hashes": int(conflicts),
        "near_duplicate_pairs": len(dup_pairs),
        "per_domain": {
            dom: {
                "n": int(g.label.notna().sum()),
                "label_counts": {
                    LABELS[int(k)]: int(v) for k, v in g["label"].value_counts().items()
                },
                "median_words": float(g["text"].str.split().str.len().median()),
            }
            for dom, g in df.groupby("domain")
        },
    }
    df.drop(columns=["_hash"]).to_csv(PROC / "unified.csv", index=False)
    (RESULTS / "unified_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

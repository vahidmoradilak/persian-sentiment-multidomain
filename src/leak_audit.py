"""Verification of near-duplicate pairs produced by the LSH pre-pass.

The LSH pass over-generates pairs; every candidate is confirmed with a Jaccard
similarity on 5-character shingles. Pairs above ``threshold`` are reported and
can be removed from the training data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def shingle_set(text: str, k: int = 5) -> frozenset:
    if len(text) < k:
        return frozenset({text})
    return frozenset(text[i : i + k] for i in range(len(text) - k + 1))


def verified_near_duplicate_pairs(
    corpus_csv: str | Path,
    pairs_csv: str | Path,
    threshold: float = 0.8,
    k: int = 5,
) -> pd.DataFrame:
    texts = pd.read_csv(corpus_csv)["text"].astype(str).tolist()
    cand = pd.read_csv(pairs_csv)
    if cand.empty:
        return cand

    cache: dict[int, frozenset] = {}

    def sh(i: int) -> frozenset:
        if i not in cache:
            cache[i] = shingle_set(texts[i], k)
        return cache[i]

    keep = []
    for i, j in cand.itertuples(index=False):
        a, b = sh(i), sh(j)
        if not a or not b:
            continue
        inter = len(a & b)
        if inter == 0:
            continue
        jac = inter / (len(a) + len(b) - inter)
        if jac >= threshold:
            keep.append((i, j, jac))

    if not keep:
        return pd.DataFrame(columns=["i", "j", "jaccard"])
    return (pd.DataFrame(keep, columns=["i", "j", "jaccard"])
              .sort_values("jaccard", ascending=False)
              .reset_index(drop=True))

# -*- coding: utf-8 -*-
"""Measure ALBERT tokenizer truncation at the 48-token limit on saved test sets.

The ALBERT-fa fine-tuning capped sequences at 48 tokens.  This script reloads
the cached tokenizer and the exact test indices saved in
transformer_predictions.csv.gz, then reports how many test items exceed 48
tokens (token counts include special tokens, as in the fine-tuning run).

Writes results/albert_truncation.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"
MODEL = "m3hrdadfi/albert-fa-base-v2"
MAX_LEN = 48


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    df = pd.read_csv(PROC / "unified.csv")
    tp = pd.read_csv(RESULTS / "transformer_predictions.csv.gz")
    out = {}
    for dom in ("deepsentipers", "snappfood", "digikala"):
        sub = df[df.domain == dom].drop_duplicates("text").reset_index(drop=True)
        saved = tp[tp.domain == dom].reset_index(drop=True)
        idx = saved["idx"].to_numpy()
        texts = sub["text"].astype(str).to_numpy()[idx]
        lens = np.array([len(tok.encode(t, add_special_tokens=True,
                                        truncation=False)) for t in texts])
        out[dom] = {
            "n_test": int(len(texts)),
            "max_len": MAX_LEN,
            "truncated_gt_max_len": int((lens > MAX_LEN).sum()),
            "trunc_rate": float((lens > MAX_LEN).mean()),
            "median_tokens": float(np.median(lens)),
            "p95_tokens": float(np.percentile(lens, 95)),
            "max_tokens": int(lens.max()),
            "tokenizer": type(tok).__name__,
        }
        print(dom, out[dom])
    (RESULTS / "albert_truncation.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

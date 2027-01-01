# -*- coding: utf-8 -*-
"""Reviewer revision: sensitivity of the in-domain baselines to removing
verified near-duplicate pairs (Jaccard >= 0.8 on 5-char shingles).

Same 5-fold x 3-seed stratified protocol and the same five models as
run_baselines.py; the only change is that, inside every domain, the second
item (j) of each verified within-domain near-duplicate pair is dropped before
splitting.  Existing outputs in results/ are not overwritten.

Outputs
    results/baselines_drop_neardup_folds.csv
    results/baselines_drop_neardup_summary.csv
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

from leak_audit import verified_near_duplicate_pairs
from run_baselines import (
    LABELS,
    PROC,
    RESULTS,
    build_features,
    group_stratified_folds,
    models,
)


def main() -> None:
    df = pd.read_csv(PROC / "unified.csv")
    df["orig"] = np.arange(len(df))
    nd = verified_near_duplicate_pairs(PROC / "unified.csv", PROC / "near_duplicates.csv")

    rows = []
    meta = {}
    for domain in ["digikala", "snappfood", "deepsentipers"]:
        sub = (df[df.domain == domain]
               .drop_duplicates(subset=["text"]).reset_index(drop=True))
        n_unique = len(sub)
        pos_of = dict(zip(sub["orig"], np.arange(len(sub))))
        dom_pairs = [
            (pos_of[int(i)], pos_of[int(j)], float(s))
            for i, j, s in nd.itertuples(index=False)
            if int(i) in pos_of and int(j) in pos_of
        ]
        drop = {j for _, j, _ in dom_pairs}
        keep = np.ones(len(sub), dtype=bool)
        keep[list(drop)] = False
        sub = sub[keep].reset_index(drop=True)
        meta[domain] = {"n_unique": n_unique, "n_dropped": len(drop),
                        "n_remaining": len(sub)}
        print(f"[{domain}] dropped {len(drop)} -> {len(sub)} rows", flush=True)

        y = sub["label"].to_numpy()
        lab_present = np.unique(y)
        texts = sub["text"].to_numpy()

        for seed in range(3):
            # same call as run_baselines (fold assignment is stratified k-fold)
            _ = group_stratified_folds(y, sub["split_group"].to_numpy(), 5, seed)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for tr, te in skf.split(texts, y):
                blocks = build_features(pd.Series(texts[tr]), pd.Series(texts[te]))
                for name, (feat, clf) in models().items():
                    Xtr, Xte = blocks[feat]
                    t0 = time.time()
                    clf.fit(Xtr, y[tr])
                    p = clf.predict(Xte)
                    rows.append({
                        "domain": domain, "seed": seed, "model": name,
                        "feature": feat, "n_train": len(tr), "n_test": len(te),
                        "fit_s": round(time.time() - t0, 1),
                        "accuracy": accuracy_score(y[te], p),
                        "macro_f1": f1_score(y[te], p, average="macro",
                                             labels=lab_present, zero_division=0),
                        "mcc": matthews_corrcoef(y[te], p),
                    })
            print(f"[{domain}] seed {seed} done", flush=True)

    res = pd.DataFrame(rows)
    agg = {"accuracy": ("accuracy", "mean"), "acc_std": ("accuracy", "std"),
           "macro_f1": ("macro_f1", "mean"), "f1_std": ("macro_f1", "std"),
           "mcc": ("mcc", "mean"), "fit_s": ("fit_s", "mean")}
    summ = (res.groupby(["domain", "model"]).agg(**agg).round(4).reset_index())
    res.to_csv(RESULTS / "baselines_drop_neardup_folds.csv", index=False)
    summ.to_csv(RESULTS / "baselines_drop_neardup_summary.csv", index=False)
    (RESULTS / "baselines_drop_neardup_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()

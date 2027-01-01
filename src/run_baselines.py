"""In-domain baselines with a leakage-safe protocol.

What the protocol protects against
----------------------------------
* exact duplicates / near duplicates of test items leaking into the train fold
* statistics of the validation fold leaking into the vectoriser
* threshold tuning on the test fold (never done here)

Run
---
python run_baselines.py --seeds 3 --folds 5 --smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from leak_audit import verified_near_duplicate_pairs

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
LABELS = [0, 1, 2]


# ---------------------------------------------------------------------------
# fold construction
# ---------------------------------------------------------------------------
def group_stratified_folds(y: np.ndarray, groups: np.ndarray, folds: int, seed: int):
    """Stratified k-fold where whole groups stay on one side of the split."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)

    # group -> majority label (ties broken deterministically)
    lut = {}
    for g in uniq:
        vals, counts = np.unique(y[groups == g], return_counts=True)
        lut[g] = vals[np.lexsort((vals, counts))[-1]]

    fold_of_group = {g: -1 for g in uniq}
    load = np.zeros(folds)
    label_load = np.zeros((folds, len(LABELS)))
    for g in uniq:
        f = int(np.argmin(label_load[:, lut[g]] + 1e-6 * load))
        fold_of_group[g] = f
        load[f] += 1
        label_load[f, lut[g]] += 1

    fold_idx = np.array([fold_of_group[g] for g in groups])
    for f in range(folds):
        if not np.any(fold_idx == f):  # safety: rebalance empties
            i = int(np.argmax(load))
            moved = np.where(fold_idx == i)[0][: max(1, len(np.where(fold_idx == i)[0]) // 2)]
            fold_idx[moved] = f
            load[f] += len(moved)
            load[i] -= len(moved)
    return fold_idx


# ---------------------------------------------------------------------------
# feature blocks
# ---------------------------------------------------------------------------
def build_features(Xtr: pd.Series, Xte: pd.Series):
    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200_000,
        sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=400_000,
        sublinear_tf=True,
    )
    Wtr = word_vec.fit_transform(Xtr)
    Wte = word_vec.transform(Xte)
    Ctr = char_vec.fit_transform(Xtr)
    Cte = char_vec.transform(Xte)
    return {
        "word": (Wtr, Wte),
        "char": (Ctr, Cte),
        "char+word": (sparse.hstack([Ctr, Wtr]).tocsr(),
                      sparse.hstack([Cte, Wte]).tocsr()),
    }


def models():
    return {
        "SVC-word": ("word", LinearSVC(C=1.0)),
        "SVC-char": ("char", LinearSVC(C=1.0)),
        "SVC-char+word": ("char+word", LinearSVC(C=1.0)),
        "LogReg-char+word": ("char+word", LogisticRegression(
            C=4.0, max_iter=2000, n_jobs=-1)),
        "NB-word": ("word", MultinomialNB(alpha=0.5)),
    }


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*",
                    default=["digikala", "snappfood", "deepsentipers"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--drop-near-dup", action="store_true",
                    help="remove verified near-duplicate pairs before splitting")
    args = ap.parse_args()

    if args.smoke:
        args.folds, args.seeds = 2, 1

    df = pd.read_csv(PROC / "unified.csv")
    df["orig"] = np.arange(len(df))   # unified.csv row ids used by the LSH pairs
    nd = verified_near_duplicate_pairs(PROC / "unified.csv", PROC / "near_duplicates.csv")

    rows, preds = [], []
    for domain in args.domains:
        sub = df[df.domain == domain].drop_duplicates(subset=["text"]).reset_index(drop=True)
        y = sub["label"].to_numpy()

        # map global near-duplicate pairs to positions inside this domain subset
        if len(nd):
            pos_of = dict(zip(sub["orig"], np.arange(len(sub))))
            dom_pairs = [
                (pos_of[int(i)], pos_of[int(j)], float(s))
                for i, j, s in nd.itertuples(index=False)
                if int(i) in pos_of and int(j) in pos_of
            ]
        else:
            dom_pairs = []

        if args.drop_near_dup and dom_pairs:
            drop = {j for _, j, _ in dom_pairs}
            keep = np.ones(len(sub), dtype=bool)
            keep[list(drop)] = False
            sub = sub[keep].reset_index(drop=True)
            print(f"[{domain}] removed {len(drop)} near-duplicates -> {len(sub)} rows")
        y = sub["label"].to_numpy()
        lab_present = np.unique(y)
        per_class = {f"f1_{LABELS[l]}": l for l in lab_present}

        groups = sub["split_group"].to_numpy()
        texts = sub["text"].to_numpy()

        # contamination rate if near-duplicates were NOT removed
        contaminated = 0
        pair_sets = defaultdict(set)
        for i, j, _ in dom_pairs:
            pair_sets[i].add(j)
            pair_sets[j].add(i)

        for seed in range(args.seeds):
            folds = group_stratified_folds(y, groups, args.folds, seed)
            skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)
            for tr, te in skf.split(texts, y):
                blocks = build_features(pd.Series(texts[tr]), pd.Series(texts[te]))

                if pair_sets:
                    tr_set = set(tr)
                    contaminated += sum(
                        1 for t in te if pair_sets.get(t, set()) & tr_set
                    )

                for name, (feat, clf) in models().items():
                    Xtr, Xte = blocks[feat]
                    t0 = time.time()
                    clf.fit(Xtr, y[tr])
                    p = clf.predict(Xte)
                    rows.append({
                        "domain": domain, "seed": seed,
                        "model": name, "feature": feat,
                        "n_train": len(tr), "n_test": len(te),
                        "fit_s": round(time.time() - t0, 1),
                        "accuracy": accuracy_score(y[te], p),
                        "macro_f1": f1_score(y[te], p, average="macro",
                                            labels=lab_present, zero_division=0),
                        "mcc": matthews_corrcoef(y[te], p),
                        **{k: v for k, v in zip(
                            per_class,
                            f1_score(y[te], p, average=None,
                                     labels=lab_present, zero_division=0))},
                    })
                    preds.append(pd.DataFrame({
                        "domain": domain, "seed": seed, "model": name,
                        "idx": np.arange(len(te)), "y": y[te], "pred": p,
                    }))
            print(f"[{domain}] seed {seed} done")

        if len(nd):
            print(f"[{domain}] contaminated test items (near-dup in train): "
                  f"{contaminated}/{len(sub) * args.folds * args.seeds}")

    res = pd.DataFrame(rows)
    agg = {"accuracy": ("accuracy", "mean"), "acc_std": ("accuracy", "std"),
           "macro_f1": ("macro_f1", "mean"), "f1_std": ("macro_f1", "std"),
           "mcc": ("mcc", "mean"), "fit_s": ("fit_s", "mean")}
    agg.update({c: (c, "mean") for c in res.columns if c.startswith("f1_")})
    summ = (res.groupby(["domain", "model"]).agg(**agg)
              .round(4).reset_index())
    res.to_csv(RESULTS / "baselines_folds.csv", index=False)
    summ.to_csv(RESULTS / "baselines_summary.csv", index=False)
    pd.concat(preds).to_csv(RESULTS / "baselines_predictions.csv.gz",
                            index=False, compression="gzip")
    (RESULTS / "baselines_meta.json").write_text(json.dumps({
        "folds": args.folds, "seeds": args.seeds,
        "domains": args.domains, "drop_near_dup": args.drop_near_dup,
        "seed": SEED,
    }, indent=2), encoding="utf-8")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    from collections import defaultdict

    main()

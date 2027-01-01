"""Cross-domain experiment: leave-one-domain-out + few-shot learning curve.

For every held-out (target) domain the model is trained on the remaining two
domains and evaluated on the target, optionally with k labelled target examples
per class.  Classical models only here; transformer numbers are merged from
Colab (notebooks/fine_tune_colab.ipynb).

Leakage protection
------------------
* exact duplicates removed within each domain
* verified near-duplicate pairs (Jaccard >= 0.8 on 5-gram shingles) removed on
  cross-domain boundaries too, so no target item can leak into the source
* the held-out test split is never used for training or early stopping
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from leak_audit import verified_near_duplicate_pairs

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
SHOTS = [0, 5, 25, 100, 500]
REPEATS = 5


def build_features(Xtr, Xte):
    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200_000,
        sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=400_000,
        sublinear_tf=True)
    Wtr, Wte = word_vec.fit_transform(Xtr), word_vec.transform(Xte)
    Ctr, Cte = char_vec.fit_transform(Xtr), char_vec.transform(Xte)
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
        "NB-word": ("word", MultinomialNB(alpha=0.5)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", nargs="*", type=int, default=SHOTS)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--keep-cross-dups", action="store_true")
    ap.add_argument("--domains", nargs="*",
                    default=["digikala", "snappfood", "deepsentipers"])
    args = ap.parse_args()

    df = pd.read_csv(PROC / "unified.csv")
    # row numbers of unified.csv are the ids used by the near-duplicate pairs
    domain_of = dict(zip(df.index, df["domain"]))   # before any de-duplication
    df["orig"] = np.arange(len(df))
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    nd = verified_near_duplicate_pairs(
        PROC / "unified.csv", PROC / "near_duplicates.csv")
    keep = set(df["orig"])
    pos_of = dict(zip(df["orig"], np.arange(len(df))))
    if len(nd):
        valid = [
            (pos_of[i], pos_of[j], s)
            for i, j, s in nd.itertuples(index=False)
            if i in keep and j in keep
        ]
        nd = pd.DataFrame(valid, columns=["i", "j", "jaccard"])

    rows, pred_rows = [], []
    for target in args.domains:
        src_all = df[df.domain != target].reset_index(drop=True)

        if not args.keep_cross_dups and len(nd):
            drop_texts = set()
            for i, j, _ in nd.itertuples(index=False):
                da, db = df.at[int(i), "domain"], df.at[int(j), "domain"]
                if da == db:
                    continue
                if da == target and db != target:
                    drop_texts.add(df.at[int(j), "text"])
                elif db == target and da != target:
                    drop_texts.add(df.at[int(i), "text"])
            src_all = src_all[~src_all["text"].isin(drop_texts)].reset_index(drop=True)
            print(f"[{target}] cross-boundary near-dups removed from source: "
                  f"{len(drop_texts)}")

        te_all = df[df.domain == target].reset_index(drop=True)

        for rep in range(args.repeats):
            pool, test = train_test_split(
                te_all, test_size=0.2, stratify=te_all["label"],
                random_state=SEED + rep)

            for k in args.shots:
                if k == 0:
                    tr = src_all
                else:
                    shot = pd.concat([
                        pool[pool["label"] == c].sample(
                            n=min(k, int((pool["label"] == c).sum())),
                            random_state=SEED + rep)
                        for c in np.unique(pool["label"])
                    ], ignore_index=True)
                    tr = pd.concat([src_all, shot], ignore_index=True)

                y_tr = tr["label"].to_numpy()
                y_te = test["label"].to_numpy()
                # Macro-F1 is averaged over the classes actually present in the
                # target test fold (two for SnappFood, three elsewhere), matching
                # the in-domain baselines, label-space controls and bootstrap.
                lab_present = np.unique(y_te)
                blocks = build_features(tr["text"], test["text"])

                preds = {}
                for name, (feat, clf) in models().items():
                    Xtr, Xte = blocks[feat]
                    clf.fit(Xtr, y_tr)
                    preds[name] = clf.predict(Xte)
                    rows.append({
                        "target": target, "shot": k, "repeat": rep,
                        "model": name, "n_train": len(y_tr),
                        "accuracy": accuracy_score(y_te, preds[name]),
                        "macro_f1": f1_score(y_te, preds[name], average="macro",
                                            labels=lab_present, zero_division=0),
                        "mcc": matthews_corrcoef(y_te, preds[name]),
                    })
                for name, p in preds.items():
                    pred_rows.append(pd.DataFrame({
                        "target": target, "shot": k, "repeat": rep,
                        "model": name, "idx": np.arange(len(y_te)),
                        "y": y_te, "pred": p}))
        print(f"[{target}] done")

    res = pd.DataFrame(rows)
    summ = (res.groupby(["target", "model", "shot"])
              .agg(accuracy=("accuracy", "mean"), acc_std=("accuracy", "std"),
                   macro_f1=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                   mcc=("mcc", "mean"))
              .round(4).reset_index())
    summ.to_csv(RESULTS / "lodo_summary.csv", index=False)
    res.to_csv(RESULTS / "lodo_runs.csv", index=False)
    pd.concat(pred_rows).to_csv(RESULTS / "lodo_predictions.csv.gz",
                               index=False, compression="gzip")
    (RESULTS / "lodo_meta.json").write_text(json.dumps({
        "shots": args.shots, "repeats": args.repeats,
        "keep_cross_dups": args.keep_cross_dups, "domains": args.domains,
        "seed": SEED,
    }, indent=2), encoding="utf-8")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Reviewer-requested label-space and few-shot control experiments.

A. Shared binary task on all three corpora (5-fold CV x 3 seeds, SVC-word):
   - binary_excl  : {negative, positive}, neutral rows excluded
   - binary_pos   : positive vs (negative + neutral), neutral folded into negative
   The three-class reference on the two neutral-bearing corpora comes from the
   full in-domain table (Table 2).

B. Target-only few-shot vs source+target mixed (SVC-char+word):
   For each target, repetition and k, train on *only* the k-per-class labelled
   target examples (same sampled rows and same test split as run_lodo.py) and
   compare with the mixed model in lodo_runs.csv.

Outputs
    results/label_space_results.csv
    results/fewshot_target_only.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"

SEED = 42
DOMAINS = ["snappfood", "digikala", "deepsentipers"]
SHOTS = [5, 25, 100, 500]
REPEATS = 5


def word_features(tr_texts, te_texts):
    v = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                        max_features=200_000, sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b")
    return v.fit_transform(tr_texts), v.transform(te_texts)


def char_word_features(tr_texts, te_texts):
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                         max_features=200_000, sublinear_tf=True,
                         token_pattern=r"(?u)\b\w+\b")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                         max_features=400_000, sublinear_tf=True)
    from scipy import sparse
    Wtr, Wte = wv.fit_transform(tr_texts), wv.transform(te_texts)
    Ctr, Cte = cv.fit_transform(tr_texts), cv.transform(te_texts)
    return (sparse.hstack([Ctr, Wtr]).tocsr(),
            sparse.hstack([Cte, Wte]).tocsr())


def label_space() -> pd.DataFrame:
    df = pd.read_csv(PROC / "unified.csv")
    rows = []
    for domain in DOMAINS:
        sub = (df[df.domain == domain].drop_duplicates(subset=["text"])
               .reset_index(drop=True))
        texts = sub["text"].astype(str).to_numpy()
        y3 = sub["label"].to_numpy()
        tasks = []
        keep = y3 != 1
        tasks.append(("binary_excl", texts[keep], np.where(y3[keep] == 2, 1, 0)))
        if domain != "snappfood":
            tasks.append(("binary_pos_vs_rest", texts, np.where(y3 == 2, 1, 0)))
        for task, X, y in tasks:
            for seed in (0, 1, 2):
                skf = StratifiedKFold(5, shuffle=True, random_state=SEED + seed)
                scores = []
                for tr, te in skf.split(X, y):
                    A, B = word_features(X[tr], X[te])
                    p = LinearSVC(C=1.0).fit(A, y[tr]).predict(B)
                    scores.append((accuracy_score(y[te], p),
                                   f1_score(y[te], p, average="macro",
                                            labels=np.unique(y), zero_division=0),
                                   matthews_corrcoef(y[te], p)))
                a = np.array(scores)
                row = {"domain": domain, "task": task, "model": "SVC-word",
                       "n": len(X), "seed": seed,
                       "accuracy": round(float(a[:, 0].mean()), 4),
                       "macro_f1": round(float(a[:, 1].mean()), 4),
                       "mcc": round(float(a[:, 2].mean()), 4)}
                rows.append(row)
            agg = pd.DataFrame([r for r in rows if r["domain"] == domain
                                and r["task"] == task])
            print(f"[{domain}][{task}] n={len(X)} "
                  f"acc={agg.accuracy.mean():.4f} f1={agg.macro_f1.mean():.4f}",
                  flush=True)
    out = pd.DataFrame(rows)
    # aggregate the three seeds
    summ = (out.groupby(["domain", "task", "model", "n"])
               .agg(accuracy=("accuracy", "mean"), acc_std=("accuracy", "std"),
                    macro_f1=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                    mcc=("mcc", "mean")).round(4).reset_index())
    out.to_csv(RESULTS / "label_space_runs.csv", index=False)
    summ.to_csv(RESULTS / "label_space_results.csv", index=False)
    return summ


def fewshot_target_only() -> pd.DataFrame:
    df = pd.read_csv(PROC / "unified.csv")
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    rows = []
    for target in DOMAINS:
        te_all = df[df.domain == target].reset_index(drop=True)
        y_all = te_all["label"].to_numpy()
        present = np.unique(y_all)
        for rep in range(REPEATS):
            pool, test = train_test_split(
                te_all, test_size=0.2, stratify=te_all["label"],
                random_state=SEED + rep)
            te_texts = test["text"].astype(str).to_numpy()
            y_te = test["label"].to_numpy()
            for k in SHOTS:
                shot = pd.concat([
                    pool[pool["label"] == c].sample(
                        n=min(k, int((pool["label"] == c).sum())),
                        random_state=SEED + rep)
                    for c in np.unique(pool["label"])
                ], ignore_index=True)
                A, B = char_word_features(shot["text"].astype(str).to_numpy(),
                                          te_texts)
                p = LinearSVC(C=1.0).fit(A, shot["label"].to_numpy()).predict(B)
                rows.append({
                    "target": target, "shot": k, "repeat": rep,
                    "n_train": len(shot), "n_test": len(test),
                    "accuracy": round(accuracy_score(y_te, p), 4),
                    "macro_f1": round(f1_score(y_te, p, average="macro",
                                               labels=present, zero_division=0), 4),
                    "mcc": round(matthews_corrcoef(y_te, p), 4),
                })
            print(f"[target-only][{target}][rep{rep}] done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "fewshot_target_only_runs.csv", index=False)
    summ = (out.groupby(["target", "shot"])
               .agg(n_train=("n_train", "mean"), n_test=("n_test", "mean"),
                    accuracy=("accuracy", "mean"), acc_std=("accuracy", "std"),
                    macro_f1=("macro_f1", "mean"), f1_std=("macro_f1", "std"))
               .round(4).reset_index())
    summ.to_csv(RESULTS / "fewshot_target_only.csv", index=False)
    return summ


if __name__ == "__main__":
    print("=== A. shared binary label space ===")
    s = label_space()
    print(s.to_string(index=False))
    print("\n=== B. target-only few-shot ===")
    print(fewshot_target_only().to_string(index=False))

# -*- coding: utf-8 -*-
"""Paired surface baseline on the *same* indices as the ALBERT-fa experiment.

Reproduces the exact group-aware 80/20 split (and the same 6000-sample cap)
used by run_transformer_cpu.py, trains LogReg/SVC on TF-IDF char+word on the
same fit_idx, and evaluates on the same test_idx as the saved ALBERT
predictions.  Adds a paired McNemar test (exact binomial) and write times.

Outputs
    results/transformer_paired.csv
    results/transformer_surface_predictions.csv.gz
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"

SEED = 42
MAX_TRAIN = 6000
MAX_TEST = 3000
DOMAINS = ["deepsentipers", "snappfood", "digikala"]


def split_indices(texts, y, groups):
    uniq = np.unique(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(uniq)
    n_test_groups = max(1, int(round(0.2 * len(uniq))))
    test_groups = set(uniq[:n_test_groups])
    is_test = np.array([g in test_groups for g in groups])
    tr_idx = np.where(~is_test)[0]
    te_idx = np.where(is_test)[0]
    if len(tr_idx) > MAX_TRAIN:
        tr_idx, _ = train_test_split(tr_idx, train_size=MAX_TRAIN,
                                     stratify=y[tr_idx], random_state=SEED)
    if len(te_idx) > MAX_TEST:
        te_idx, _ = train_test_split(te_idx, train_size=MAX_TEST,
                                     stratify=y[te_idx], random_state=SEED)
    fit_idx, val_idx = train_test_split(tr_idx, test_size=0.1,
                                        stratify=y[tr_idx], random_state=SEED)
    return fit_idx, val_idx, te_idx


def build_feats(tr_texts, te_texts):
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                         max_features=200_000, sublinear_tf=True,
                         token_pattern=r"(?u)\b\w+\b")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                         max_features=400_000, sublinear_tf=True)
    Wtr, Wte = wv.fit_transform(tr_texts), wv.transform(te_texts)
    Ctr, Cte = cv.fit_transform(tr_texts), cv.transform(te_texts)
    return (sparse.hstack([Ctr, Wtr]).tocsr(),
            sparse.hstack([Cte, Wte]).tocsr())


def main() -> None:
    df = pd.read_csv(PROC / "unified.csv")
    tf = pd.read_csv(RESULTS / "transformer_predictions.csv.gz")
    tf_res = pd.read_csv(RESULTS / "transformer_results.csv")
    rows, pred_rows = [], []
    for domain in DOMAINS:
        sub = df[df.domain == domain].drop_duplicates(
            subset=["text"]).reset_index(drop=True)
        y = sub["label"].to_numpy()
        texts = sub["text"].astype(str).to_numpy()
        groups = sub["split_group"].astype(str).to_numpy()
        fit_idx, val_idx, te_idx = split_indices(texts, y, groups)

        saved = tf[tf.domain == domain].reset_index(drop=True)
        # check exact match between reproduced test indices and saved ALBERT rows
        assert np.array_equal(saved["idx"].to_numpy(), te_idx), (
            domain, len(saved), len(te_idx))
        assert np.array_equal(saved["y"].to_numpy(), y[te_idx]), domain
        print(f"[{domain}] reproduced split: fit={len(fit_idx)} "
              f"val={len(val_idx)} test={len(te_idx)} | ALBERT acc="
              f"{accuracy_score(saved.y, saved.pred):.4f}", flush=True)

        t0 = time.time()
        Xtr, Xte = build_feats(texts[fit_idx], texts[te_idx])
        vec_s = time.time() - t0
        for name, clf in (
            ("LogReg-char+word", LogisticRegression(C=4.0, max_iter=2000)),
            ("SVC-char+word", LinearSVC(C=1.0)),
            ("SVC-word", None),
        ):
            t1 = time.time()
            if clf is None:
                # word-only SVC: rebuild word features separately
                wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                     max_features=200_000, sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")
                A = wv.fit_transform(texts[fit_idx])
                B = wv.transform(texts[te_idx])
                clf = LinearSVC(C=1.0)
            else:
                A, B = Xtr, Xte
            clf.fit(A, y[fit_idx])
            pred = clf.predict(B)
            fit_s = time.time() - t1
            yt = y[te_idx]
            present = np.unique(yt)
            acc = accuracy_score(yt, pred)
            f1 = f1_score(yt, pred, average="macro", labels=present,
                          zero_division=0)
            mcc = matthews_corrcoef(yt, pred)
            row = {
                "domain": domain, "surface": name, "n_train": len(fit_idx),
                "n_test": len(te_idx), "accuracy": round(acc, 4),
                "macro_f1": round(f1, 4), "mcc": round(mcc, 4),
                "fit_s": round(fit_s, 2),
            }
            if name == "LogReg-char+word":
                alb = saved["pred"].to_numpy(dtype=int)
                b = int(((pred == yt) & (alb != yt)).sum())  # surface right, ALBERT wrong
                c = int(((pred != yt) & (alb == yt)).sum())  # ALBERT right, surface wrong
                p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) else 1.0
                row.update({
                    "albert_accuracy": round(accuracy_score(yt, alb), 4),
                    "albert_macro_f1": round(f1_score(yt, alb, average="macro",
                                                      labels=present), 4),
                    "delta_f1_albert_minus_surface": round(
                        f1_score(yt, alb, average="macro", labels=present)
                        - f1, 4),
                    "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": round(p, 6),
                })
                pred_rows.append(pd.DataFrame({
                    "domain": domain, "idx": te_idx, "y": yt,
                    "albert": alb, "surface": pred}))
            rows.append(row)
            print(f"  {name}: acc={acc:.4f} f1={f1:.4f} mcc={mcc:.4f} "
                  f"fit_s={fit_s:.1f}"
                  + (f" | ALBERT delta={row['delta_f1_albert_minus_surface']:+.4f} "
                     f"McNemar p={row['mcnemar_p']}" if "mcnemar_p" in row else ""),
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "transformer_paired.csv", index=False)
    pd.concat(pred_rows).to_csv(RESULTS / "transformer_surface_predictions.csv.gz",
                                index=False, compression="gzip")
    print("\nwrote transformer_paired.csv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

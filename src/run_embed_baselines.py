"""Adds the fastText representation-learning baseline promised in the proposal.

For every domain and every cross-validation fold a gensim FastText model
(subword n-grams 3-5, dim 100, CBOW) is trained **only on the training text of
that fold**; each document is then represented by

    * the unweighted mean of its token vectors        -> FastText-mean
    * an IDF-weighted mean of its token vectors       -> FastText-idf

and classified with a linear SVM.  Splits are identical to run_baselines.py
(same StratifiedKFold seeds), so the resulting predictions can be merged into
the McNemar tests.

Outputs
    results/baselines_embed_folds.csv
    results/baselines_embed.csv          (summary, same schema as baselines_summary.csv)
    results/embed_predictions.csv.gz     (same schema as baselines_predictions.csv.gz)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import FastText
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"
LABELS = [0, 1, 2]


def doc_vectors(model, texts_tr, texts_te, idf: bool):
    """Mean (optionally IDF-weighted) FastText vector for every document.

    The token->vector product is done as a sparse matrix multiplication, which
    is orders of magnitude faster than looping over tokens in Python.  Only
    in-vocabulary tokens contribute (min_count = 3), so the representation is
    fitted on the training text and applied unchanged to the test text.
    """
    wv = model.wv
    vocab = {t: i for i, t in enumerate(wv.index_to_key)}
    emb = np.asarray(wv.vectors, dtype=np.float32)

    vec = TfidfVectorizer(analyzer="word", tokenizer=str.split,
                          preprocessor=None, lowercase=False,
                          vocabulary=vocab, use_idf=idf, norm="l2",
                          sublinear_tf=True)
    Xtr = vec.fit_transform([str(t) for t in texts_tr])
    Xte = vec.transform([str(t) for t in texts_te])
    return normalize(Xtr @ emb), normalize(Xte @ emb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*",
                    default=["digikala", "snappfood", "deepsentipers"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(PROC / "unified.csv")
    rows, preds = [], []

    folds_path = RESULTS / "baselines_embed_folds.csv"
    done = set()
    if folds_path.exists():
        prev = pd.read_csv(folds_path).drop_duplicates(
            subset=["domain", "seed", "fold", "model"])
        rows = prev.to_dict(orient="records")
        done = set(zip(prev.domain, prev.seed, prev.fold, prev.model))
        print(f"resume: {len(done)} (domain, seed, fold, model) rows already complete",
              flush=True)

    for domain in args.domains:
        sub = df[df.domain == domain].drop_duplicates(subset=["text"]).reset_index(drop=True)
        y = sub["label"].to_numpy()
        texts = sub["text"].to_numpy()
        present = np.unique(y)

        for seed in range(args.seeds):
            for fold, (tr, te) in enumerate(
                    StratifiedKFold(args.folds, shuffle=True,
                                    random_state=seed).split(texts, y)):
                if (domain, seed, fold, "FastText-mean") in done and \
                        (domain, seed, fold, "FastText-idf") in done:
                    continue
                docs = [str(t).split() for t in texts[tr]]
                t0 = time.time()
                ft = FastText(sentences=docs, vector_size=100, window=5,
                              min_count=3, epochs=5, sg=0, workers=args.workers,
                              min_n=3, max_n=5, bucket=200_000, seed=42)
                fit_s = time.time() - t0

                for variant, use_idf in (("FastText-mean", False),
                                         ("FastText-idf", True)):
                    Xtr, Xte = doc_vectors(ft, texts[tr], texts[te], use_idf)
                    clf = LinearSVC(C=1.0).fit(Xtr, y[tr])
                    p = clf.predict(Xte)
                    rows.append({
                        "domain": domain, "seed": seed, "fold": fold,
                        "model": variant,
                        "feature": "embedding", "n_train": len(tr),
                        "n_test": len(te), "fit_s": round(fit_s, 1),
                        "accuracy": accuracy_score(y[te], p),
                        "macro_f1": f1_score(y[te], p, average="macro",
                                             labels=present, zero_division=0),
                        "mcc": matthews_corrcoef(y[te], p),
                        "f1_0": f1_score(y[te], p, average=None, labels=present,
                                         zero_division=0)[list(present).index(0)]
                        if 0 in present else np.nan,
                        "f1_1": f1_score(y[te], p, average=None, labels=present,
                                         zero_division=0)[list(present).index(1)]
                        if 1 in present else np.nan,
                        "f1_2": f1_score(y[te], p, average=None, labels=present,
                                         zero_division=0)[list(present).index(2)]
                        if 2 in present else np.nan,
                    })
                    preds.append(pd.DataFrame({
                        "domain": domain, "seed": seed, "model": variant,
                        "idx": np.arange(len(te)), "y": y[te], "pred": p,
                    }))
                print(f"[{domain}] seed {seed} fold {fold} "
                      f"({fit_s:.1f}s) f1={rows[-1]['macro_f1']:.4f}", flush=True)
                # flush after every fold so an interruption never loses work
                pd.DataFrame(rows).to_csv(folds_path, index=False)
                if preds:
                    pp = RESULTS / "embed_predictions.csv.gz"
                    pd.concat(preds).to_csv(
                        pp, mode="a", header=not pp.exists(), index=False,
                        compression="gzip")
                    preds = []

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "baselines_embed_folds.csv", index=False)
    summ = (res.groupby(["domain", "model"])
               .agg(accuracy=("accuracy", "mean"), acc_std=("accuracy", "std"),
                    macro_f1=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                    mcc=("mcc", "mean"), fit_s=("fit_s", "mean"),
                    f1_0=("f1_0", "mean"), f1_1=("f1_1", "mean"),
                    f1_2=("f1_2", "mean"))
               .round(4).reset_index())
    summ.to_csv(RESULTS / "baselines_embed.csv", index=False)
    if preds:
        pp = RESULTS / "embed_predictions.csv.gz"
        pd.concat(preds).to_csv(pp, mode="a", header=not pp.exists(),
                                index=False, compression="gzip")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()

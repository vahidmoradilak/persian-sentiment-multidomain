# -*- coding: utf-8 -*-
"""Reviewer revision: validation-based check of preprocessing defaults.

For DeepSentiPers only, a nested split is used: in every outer fold the
training part is split again into inner-train (80%) and validation (20%).
Each preprocessing configuration of the ablation grid is fitted on the
inner-train and scored on the validation split (mean macro-F1 over the word
and character TF-IDF + LinearSVC pipeline).  The configuration with the best
mean validation macro-F1 is selected, then evaluated on the untouched outer
test fold.  This separates configuration selection from the outer test data.

Outputs
    results/preprocess_validation_selection.csv
    results/preprocess_validation_folds.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

from load_datasets import load_raw
from preprocess_common import PersianPreprocessor, PreprocessConfig
from run_ablation import GRIDS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
SEED = 0


def feats(texts_tr, texts_te, kind: str):
    if kind == "word":
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                              max_features=200_000, sublinear_tf=True,
                              token_pattern=r"(?u)\b\w+\b")
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                              max_features=400_000, sublinear_tf=True)
    return vec.fit_transform(texts_tr), vec.transform(texts_te)


def run_pair(Xtr, ytr, Xev, yev, kind: str) -> float:
    A, B = feats(Xtr, Xev, kind)
    p = LinearSVC(C=1.0).fit(A, ytr).predict(B)
    return float(f1_score(yev, p, average="macro", labels=np.unique(yev),
                          zero_division=0))


def main() -> None:
    raw = load_raw()
    raw = raw[raw.domain == "deepsentipers"].reset_index(drop=True)
    configs = {name: PreprocessConfig(**ov) for name, ov in GRIDS["small"].items()}
    texts = {}
    for name, cfg in configs.items():
        pre = PersianPreprocessor(cfg)
        clean = [pre.clean(t) for t in raw["text"]]
        d = raw.copy()
        d["text"] = clean
        d = d[d.text.str.strip().str.len() > 0].reset_index(drop=True)
        texts[name] = d
        print(f"preprocessed {name}: {len(d)} rows", flush=True)

    y = texts["full (default)"]["label"].to_numpy()
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    fold_rows, select_rows = [], []
    fold_of = {}
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold_of[fold] = (tr, te)

    # validation scores: per config / fold / representation
    val_scores = []
    for name, d in texts.items():
        yy = d["label"].to_numpy()
        # all configs are aligned on the same non-empty rows?  Check length.
        assert len(d) == len(raw), (name, len(d), len(raw))
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(yy)), yy)):
            itr, iva = train_test_split(tr, test_size=0.2, stratify=yy[tr],
                                        random_state=100 + fold)
            xx = d["text"].to_numpy()
            for kind in ("word", "char"):
                f1 = run_pair(xx[itr], yy[itr], xx[iva], yy[iva], kind)
                val_scores.append({"config": name, "fold": fold, "features": kind,
                                   "val_macro_f1": round(f1, 5)})
        print(f"validation done: {name}", flush=True)

    val = pd.DataFrame(val_scores)
    val_mean = (val.groupby(["config", "fold"])["val_macro_f1"].mean()
                .groupby("config").agg(["mean", "std"]).reset_index()
                .sort_values("mean", ascending=False))
    print("\nValidation ranking (mean over 5 folds and 2 representations):")
    print(val_mean.to_string(index=False), flush=True)
    best = val_mean.iloc[0]["config"]
    print("selected by validation:", best, flush=True)

    # outer-test score for every config (for transparency)
    for name, d in texts.items():
        yy = d["label"].to_numpy()
        xx = d["text"].to_numpy()
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(yy)), yy)):
            for kind in ("word", "char"):
                f1 = run_pair(xx[tr], yy[tr], xx[te], yy[te], kind)
                fold_rows.append({"config": name, "fold": fold, "features": kind,
                                  "test_macro_f1": round(f1, 5)})
        print(f"outer-test done: {name}", flush=True)

    folds = pd.DataFrame(fold_rows)
    test_mean = (folds.groupby("config")["test_macro_f1"].mean()
                 .rename("test_mean").reset_index())
    val_summary = (val.groupby(["config", "features"])["val_macro_f1"].mean()
                   .unstack().reset_index())
    select = (val_mean.merge(test_mean, on="config")
              .merge(val_summary, on="config")
              .sort_values("mean", ascending=False))
    select.insert(0, "selected", select["config"] == best)
    val.to_csv(RESULTS / "preprocess_validation_folds.csv", index=False)
    folds.to_csv(RESULTS / "preprocess_test_folds.csv", index=False)
    select.round(4).to_csv(RESULTS / "preprocess_validation_selection.csv", index=False)
    print("\nSummary:")
    print(select.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

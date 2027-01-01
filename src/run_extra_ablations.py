"""Extra ablations promised in the proposal.

A3  Label granularity : DeepSentiPers with 5 / 3 / 2 classes (same features, same folds).
A4  Source contribution: for every target domain, train on ONE of the other two
    domains only (single-source transfer) and compare with the two-source model
    of the LODO experiment.

Outputs
    results/ablation_labels.csv
    results/ablation_sources.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from leak_audit import verified_near_duplicate_pairs

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"

SEED = 42


def features(texts_tr, texts_te, kind):
    if kind == "word":
        v = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                            max_features=200_000, sublinear_tf=True,
                            token_pattern=r"(?u)\b\w+\b")
    else:
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                            max_features=400_000, sublinear_tf=True)
    return v.fit_transform(texts_tr), v.transform(texts_te)


def label_granularity(folds=5):
    df = pd.read_csv(PROC / "unified.csv")
    df = df[df.domain == "deepsentipers"].drop_duplicates(subset=["text"]).reset_index(drop=True)
    rows = []
    tasks = {
        "5-class": df["label5"].to_numpy(),
        "3-class": df["label"].to_numpy(),
        "2-class": df["label"].to_numpy(),
    }
    for task, y_all in tasks.items():
        if task == "2-class":
            keep = y_all != 1
            sub, y = df[keep].reset_index(drop=True), y_all[keep]
            y = np.where(y == 0, 0, 1)
        else:
            sub, y = df.reset_index(drop=True), y_all
        present = np.unique(y)
        for kind in ("word", "char"):
            scores = []
            skf = StratifiedKFold(folds, shuffle=True, random_state=SEED)
            for tr, te in skf.split(sub["text"], y):
                Xtr, Xte = features(sub["text"].iloc[tr], sub["text"].iloc[te], kind)
                p = LinearSVC(C=1.0).fit(Xtr, y[tr]).predict(Xte)
                scores.append((accuracy_score(y[te], p),
                               f1_score(y[te], p, average="macro", labels=present,
                                        zero_division=0),
                               matthews_corrcoef(y[te], p)))
            a = np.array(scores)
            rows.append({"task": task, "features": kind, "n": len(sub),
                         "accuracy": round(a[:, 0].mean(), 4),
                         "acc_std": round(a[:, 0].std(), 4),
                         "macro_f1": round(a[:, 1].mean(), 4),
                         "f1_std": round(a[:, 1].std(), 4),
                         "mcc": round(a[:, 2].mean(), 4)})
            print(f"[labels][{task}][{kind}] f1={rows[-1]['macro_f1']}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "ablation_labels.csv", index=False)
    return out


def source_contribution():
    df = pd.read_csv(PROC / "unified.csv")
    domain_of = dict(zip(df.index, df["domain"]))
    raw_texts = df["text"].astype(str).tolist()
    df["orig"] = np.arange(len(df))
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    # every distinct text maps to the raw id of its surviving global copy
    text_to_orig = dict(zip(df["text"].astype(str), df["orig"]))
    orig_domain = dict(zip(df["orig"], df["domain"]))
    # unique-text near-duplicate pairs after exact dedup (domains of survivors)
    nd = verified_near_duplicate_pairs(PROC / "unified.csv",
                                       PROC / "near_duplicates.csv")
    cross_src = {}
    for i, j, _ in nd.itertuples(index=False):
        a = text_to_orig[raw_texts[int(i)]]
        b = text_to_orig[raw_texts[int(j)]]
        if a == b:
            continue
        da, db = orig_domain[a], orig_domain[b]
        if da == db:
            continue
        cross_src.setdefault((da, db), set()).add(b)
        cross_src.setdefault((db, da), set()).add(a)

    out_path = RESULTS / "ablation_sources.csv"
    if out_path.exists():
        prev = pd.read_csv(out_path).drop_duplicates(
            subset=["target", "source", "features"])
        done = set(zip(prev.target, prev.source, prev.features))
    else:
        prev, done = pd.DataFrame(), set()
    if done:
        print(f"resume: {len(done)} source-transfer units already complete",
              flush=True)

    rows = prev.to_dict(orient="records")
    for target in ("digikala", "snappfood", "deepsentipers"):
        te = df[df.domain == target].reset_index(drop=True)
        y_te = te["label"].to_numpy()
        present = np.unique(y_te)
        others = [d for d in df.domain.unique() if d != target]
        for source in others:
            tr = df[df.domain == source].reset_index(drop=True)
            # leakage-safe: drop source items that are near-duplicates of a
            # target item of the final unique-text space (text-level pairs)
            drop = cross_src.get((target, source), set())
            if drop:
                tr = tr[~tr["orig"].isin(drop)].reset_index(drop=True)

            for kind in ("word", "char"):
                if (target, source, kind) in done:
                    print(f"[source][{target}<-{source}][{kind}] skipped",
                          flush=True)
                    continue
                Xtr, Xte = features(tr["text"], te["text"], kind)
                p = LinearSVC(C=1.0).fit(Xtr, tr["label"].to_numpy()).predict(Xte)
                rows.append({
                    "target": target, "source": source, "features": kind,
                    "n_source": len(tr), "n_test": len(te),
                    "accuracy": round(accuracy_score(y_te, p), 4),
                    "macro_f1": round(f1_score(y_te, p, average="macro",
                                               labels=present, zero_division=0), 4),
                    "mcc": round(matthews_corrcoef(y_te, p), 4),
                })
                pd.DataFrame(rows).drop_duplicates(
                    subset=["target", "source", "features"],
                ).to_csv(out_path, index=False)
                print(f"[source][{target}<-{source}][{kind}] "
                      f"f1={rows[-1]['macro_f1']}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["labels", "sources"], default=None)
    args = ap.parse_args()
    if args.only != "sources":
        print(label_granularity().to_string(index=False))
    if args.only != "labels":
        print(source_contribution().to_string(index=False))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Controlled paired single-source vs multi-source transfer experiment.

Reviewer-2 revision: for each target domain, all arms use the *same* classifier
and feature pipeline selected from source-domain cross-validation only
(Table 2 / run_lodo choice), the same five LODO 80/20 target splits, and the
same exact-dedup + cross-boundary near-duplicate cleaning as run_lodo.py.

Arms
----
single:<source>      training data = one source domain only
multi_full           training data = both source domains
multi_match:<src>    multi_full subsampled to the size of single:<src>
                     (source-proportional; controls training-set size)

Contrasts are paired on identical test items.  Uncertainty uses a two-level
paired bootstrap (draw the five repeats with replacement, then resample test
items within each drawn repeat, same indices for both arms), 2,000 replicates,
percentile 95% CI and a two-sided sign p-value.  Exact McNemar tests on accuracy
are reported per repeat.  No target labels are used for model/hyperparameter
selection.

Outputs
    results/controlled_transfer_runs.csv
    results/controlled_transfer_contrasts.csv
    results/controlled_transfer_predictions.csv.gz
    results/controlled_transfer_meta.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from leak_audit import verified_near_duplicate_pairs

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"
SEED = 42
REPEATS = 5
N_BOOT = 2000
N_CLASSES = 3
SELECTED = {"snappfood": "SVC-char+word", "digikala": "SVC-char+word",
            "deepsentipers": "SVC-word"}
SOURCES = {"snappfood": ["digikala", "deepsentipers"],
           "digikala": ["snappfood", "deepsentipers"],
           "deepsentipers": ["snappfood", "digikala"]}


def macro_f1_fast(y: np.ndarray, p: np.ndarray) -> float:
    cm = np.bincount(y * N_CLASSES + p,
                     minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    present = cm.sum(1) > 0
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)
    return float(f1[present].mean()) if present.any() else 0.0


def build_features(tr_texts, te_texts, model: str):
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                         max_features=200_000, sublinear_tf=True,
                         token_pattern=r"(?u)\b\w+\b")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                         max_features=400_000, sublinear_tf=True)
    if model == "SVC-word":
        return (wv.fit_transform(tr_texts), wv.transform(te_texts))
    Wtr, Wte = wv.fit_transform(tr_texts), wv.transform(te_texts)
    Ctr, Cte = cv.fit_transform(tr_texts), cv.transform(te_texts)
    return (sparse.hstack([Ctr, Wtr]).tocsr(),
            sparse.hstack([Cte, Wte]).tocsr())


def exact_mcnemar(y, pa, pb):
    a_ok, b_ok = pa == y, pb == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


def load_lodo_frames():
    df = pd.read_csv(PROC / "unified.csv")
    df["orig"] = np.arange(len(df))
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    nd = verified_near_duplicate_pairs(
        PROC / "unified.csv", PROC / "near_duplicates.csv")
    keep = set(df["orig"])
    pos_of = dict(zip(df["orig"], np.arange(len(df))))
    valid = [(pos_of[i], pos_of[j], s) for i, j, s in nd.itertuples(index=False)
             if i in keep and j in keep]
    nd = pd.DataFrame(valid, columns=["i", "j", "jaccard"])
    return df, nd


def source_frame(df, nd, target):
    src_all = df[df.domain != target].reset_index(drop=True)
    drop_texts = set()
    for i, j, _ in nd.itertuples(index=False):
        da, db = df.at[int(i), "domain"], df.at[int(j), "domain"]
        if da == db:
            continue
        if da == target and db != target:
            drop_texts.add(df.at[int(j), "text"])
        elif db == target and da != target:
            drop_texts.add(df.at[int(i), "text"])
    return src_all[~src_all["text"].isin(drop_texts)].reset_index(drop=True)


def main() -> None:
    t_start = time.time()
    df, nd = load_lodo_frames()
    rng = np.random.default_rng(SEED)
    run_rows, pred_frames, contrast_rows = [], [], []
    meta = {"model_by_target": SELECTED, "seed": SEED, "repeats": REPEATS,
            "n_boot": N_BOOT, "sources": SOURCES,
            "design": "same model/features/splits/cleaning as run_lodo; "
                      "size-matched multi is source-proportional subsample"}

    for target in ("snappfood", "digikala", "deepsentipers"):
        model = SELECTED[target]
        src_all = source_frame(df, nd, target)
        te_all = df[df.domain == target].reset_index(drop=True)
        a_src, b_src = SOURCES[target]

        # per-target source summary (post-cleaning)
        meta.setdefault("source_summary", {})[target] = {
            "target_n": int(len(te_all)),
            "target_class_counts": {int(k): int(v) for k, v in
                                    te_all.label.value_counts().sort_index().items()},
            "sources": {
                s: {"n": int((src_all.domain == s).sum()),
                    "class_counts": {int(k): int(v) for k, v in
                                     src_all[src_all.domain == s].label
                                     .value_counts().sort_index().items()}}
                for s in (a_src, b_src)
            },
        }

        for rep in range(REPEATS):
            pool, test = train_test_split(
                te_all, test_size=0.2, stratify=te_all["label"],
                random_state=SEED + rep)
            te_texts = test["text"].astype(str).to_numpy()
            y_te = test["label"].to_numpy()

            single_frames = {s: src_all[src_all.domain == s] for s in (a_src, b_src)}
            arms = {f"single:{s}": single_frames[s] for s in (a_src, b_src)}
            arms["multi_full"] = src_all
            for s in (a_src, b_src):
                n_target = len(single_frames[s])
                if n_target < len(src_all):
                    sub, _ = train_test_split(
                        src_all, train_size=n_target, random_state=1000 + rep,
                        stratify=src_all["domain"])
                else:
                    sub = src_all
                arms[f"multi_match:{s}"] = sub

            preds = {}
            for arm, tr in arms.items():
                t0 = time.time()
                tr = tr.reset_index(drop=True)
                Xtr, Xte = build_features(tr["text"].astype(str).to_numpy(),
                                          te_texts, model)
                clf = LinearSVC(C=1.0).fit(Xtr, tr["label"].to_numpy())
                pred = clf.predict(Xte).astype(int)
                preds[arm] = pred
                acc = accuracy_score(y_te, pred)
                f1 = f1_score(y_te, pred, average="macro",
                              labels=np.unique(y_te), zero_division=0)
                run_rows.append({
                    "target": target, "model": model, "repeat": rep,
                    "arm": arm, "n_train": len(tr),
                    "n_source_a": int((tr.domain == a_src).sum()),
                    "n_source_b": int((tr.domain == b_src).sum()),
                    "accuracy": round(float(acc), 6),
                    "macro_f1": round(float(f1), 6),
                    "mcc": round(float(matthews_corrcoef(y_te, pred)), 6),
                    "fit_s": round(time.time() - t0, 2),
                })
                pred_frames.append(pd.DataFrame({
                    "target": target, "repeat": rep, "arm": arm,
                    "idx": np.arange(len(y_te)), "y": y_te, "pred": pred}))
                print(f"[{target}][rep {rep}][{arm}] n={len(tr)} "
                      f"f1={f1:.4f} acc={acc:.4f} ({time.time()-t0:.1f}s)",
                      flush=True)

            # collect paired item arrays for contrasts
            pairs = [("multi_full", f"single:{a_src}"),
                     ("multi_full", f"single:{b_src}"),
                     (f"multi_match:{a_src}", f"single:{a_src}"),
                     (f"multi_match:{b_src}", f"single:{b_src}")]
            for arm_a, arm_b in pairs:
                pa, pb = preds[arm_a], preds[arm_b]
                da = float(f1_score(y_te, pa, average="macro",
                                    labels=np.unique(y_te), zero_division=0)
                           - f1_score(y_te, pb, average="macro",
                                      labels=np.unique(y_te), zero_division=0))
                dacc = float(accuracy_score(y_te, pa)
                             - accuracy_score(y_te, pb))
                b, c, pm = exact_mcnemar(y_te, pa, pb)
                contrast_rows.append({
                    "target": target, "model": model, "repeat": rep,
                    "contrast": f"{arm_a}_vs_{arm_b}",
                    "arm_multi": arm_a, "arm_single": arm_b,
                    "delta_f1": da, "delta_acc": dacc,
                    "mcnemar_multi_only": b, "mcnemar_single_only": c,
                    "mcnemar_p": pm,
                })

    runs = pd.DataFrame(run_rows)
    contrasts_rep = pd.DataFrame(contrast_rows)
    preds_df = pd.concat(pred_frames, ignore_index=True)

    # hierarchical paired bootstrap per (target, contrast)
    summary = []
    for (target, contrast), g in contrasts_rep.groupby(["target", "contrast"]):
        arm_a = g.arm_multi.iloc[0]
        arm_b = g.arm_single.iloc[0]
        reps = sorted(g.repeat.unique())
        per_rep = []
        items = {}
        for rep in reps:
            ga = g[g.repeat == rep].iloc[0]
            per_rep.append((ga.delta_f1, ga.delta_acc))
            d = preds_df[(preds_df.target == target) &
                         (preds_df.repeat == rep) &
                         (preds_df.arm.isin([arm_a, arm_b]))]
            pa = d[d.arm == arm_a].sort_values("idx")
            pb = d[d.arm == arm_b].sort_values("idx")
            y = pa.y.to_numpy(dtype=np.int64)
            items[rep] = (y, pa.pred.to_numpy(dtype=np.int64),
                          pb.pred.to_numpy(dtype=np.int64))
        boots_f1 = np.empty(N_BOOT)
        boots_acc = np.empty(N_BOOT)
        for i in range(N_BOOT):
            chosen = rng.choice(reps, size=len(reps), replace=True)
            vf, va = [], []
            for r in chosen:
                y, p_a, p_b = items[r]
                n = len(y)
                idx = rng.integers(0, n, n)
                vf.append(macro_f1_fast(y[idx], p_a[idx])
                          - macro_f1_fast(y[idx], p_b[idx]))
                va.append((p_a[idx] == y[idx]).mean()
                          - (p_b[idx] == y[idx]).mean())
            boots_f1[i] = np.mean(vf)
            boots_acc[i] = np.mean(va)
        lo, hi = np.percentile(boots_f1, [2.5, 97.5])
        lo_a, hi_a = np.percentile(boots_acc, [2.5, 97.5])
        p_lo = (1 + int((boots_f1 <= 0).sum())) / (N_BOOT + 1)
        p_hi = (1 + int((boots_f1 >= 0).sum())) / (N_BOOT + 1)
        p_two = min(1.0, 2 * min(p_lo, p_hi))
        summary.append({
            "target": target, "model": g.model.iloc[0],
            "contrast": contrast, "arm_multi": arm_a, "arm_single": arm_b,
            "n_repeats": len(reps),
            "n_train_multi": int(runs[(runs.target == target) &
                                      (runs.arm == arm_a)].n_train.iloc[0]),
            "n_train_single": int(runs[(runs.target == target) &
                                       (runs.arm == arm_b)].n_train.iloc[0]),
            "delta_f1_mean": round(float(g.delta_f1.mean()), 4),
            "delta_f1_ci_low": round(float(lo), 4),
            "delta_f1_ci_high": round(float(hi), 4),
            "p_boot_two_sided": round(float(p_two), 4),
            "delta_acc_mean": round(float(g.delta_acc.mean()), 4),
            "delta_acc_ci_low": round(float(lo_a), 4),
            "delta_acc_ci_high": round(float(hi_a), 4),
            "mcnemar_sig_repeats": int((g.mcnemar_p < 0.05).sum()),
            "mcnemar_p_min": round(float(g.mcnemar_p.min()), 5),
            "mcnemar_p_max": round(float(g.mcnemar_p.max()), 5),
        })
        print(f"[{target}] {contrast}: dF1={g.delta_f1.mean():+.4f} "
              f"CI=[{lo:+.4f},{hi:+.4f}] p={p_two:.4f}", flush=True)

    runs.to_csv(RESULTS / "controlled_transfer_runs.csv", index=False)
    contrasts_rep.round(6).to_csv(
        RESULTS / "controlled_transfer_repeat_contrasts.csv", index=False)
    pd.DataFrame(summary).to_csv(
        RESULTS / "controlled_transfer_contrasts.csv", index=False)
    preds_df.to_csv(RESULTS / "controlled_transfer_predictions.csv.gz",
                    index=False, compression="gzip")
    (RESULTS / "controlled_transfer_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()

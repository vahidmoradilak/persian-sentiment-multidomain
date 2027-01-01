# -*- coding: utf-8 -*-
"""Domain distance (JSD) and adaptive source weighting.

1. Jensen-Shannon divergence between the word-unigram distributions of every
   pair of corpora (unlabelled text only).
2. Relation between JSD and the single-source transfer macro-F1 reported in
   ablation_sources.csv (6 directed target<-source pairs).
3. Adaptive source weighting: train one linear SVM per source domain, convert
   decision scores to class probabilities over the shared {0,1,2} label space,
   and combine the two source models with weights w_s proportional to
   1 / JSD(target, source) (no target labels, no hyper-parameter).  Compared
   with the two single-source models and a uniform 50/50 ensemble on the same
   five repeated 80/20 target splits as run_lodo.py.

Outputs
    results/domain_jsd.csv
    results/adaptive_source_runs.csv
    results/adaptive_source_results.csv
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leak_audit import verified_near_duplicate_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"

SEED = 42
DOMAINS = ["snappfood", "digikala", "deepsentipers"]
TOKEN = re.compile(r"[\w\u200c]+", re.UNICODE)


def token_counts(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(TOKEN.findall(str(t)))
    return c


def js_divergence(ca: Counter, cb: Counter, alpha: float = 0.5) -> float:
    """Base-2 Jensen-Shannon divergence with add-alpha smoothing."""
    vocab = list(set(ca) | set(cb))
    v = len(vocab)
    a = np.array([ca.get(w, 0) for w in vocab], dtype=float) + alpha
    b = np.array([cb.get(w, 0) for w in vocab], dtype=float) + alpha
    p = a / a.sum()
    q = b / b.sum()
    m = 0.5 * (p + q)
    js = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
    return float(max(0.0, js))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def model_probs(clf: LinearSVC, X) -> np.ndarray:
    dec = clf.decision_function(X)
    classes = np.asarray(clf.classes_)
    if dec.ndim == 1:
        s = dec.astype(float)
        sd = s.std() or 1.0
        s = (s - s.mean()) / sd
        p2 = softmax(np.column_stack([-s, s]))
        out = np.zeros((len(s), 3))
        out[:, classes[0]] = p2[:, 0]
        out[:, classes[1]] = p2[:, 1]
        return out
    z = dec.astype(float)
    sd = z.std() or 1.0
    p = softmax(z / sd)          # one scalar temperature keeps argmax intact
    out = np.zeros((len(z), 3))
    for j, c in enumerate(classes):
        out[:, int(c)] = p[:, j]
    return out


def metrics(y, prob) -> tuple[float, float, float]:
    pred = prob.argmax(1)
    present = np.unique(y)
    return (accuracy_score(y, pred),
            f1_score(y, pred, average="macro", labels=present, zero_division=0),
            matthews_corrcoef(y, pred))


def main() -> None:
    df_raw = pd.read_csv(PROC / "unified.csv")
    raw_texts = df_raw["text"].astype(str).tolist()
    df = df_raw.copy()
    df["orig"] = np.arange(len(df))
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    # every distinct text maps to the raw id of its surviving global copy
    text_to_orig = dict(zip(df["text"].astype(str), df["orig"]))
    orig_domain = dict(zip(df["orig"], df["domain"]))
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

    # ------------------------------------------------ 1) pairwise word JSD
    counts = {d: token_counts(df.loc[df.domain == d, "text"])
              for d in DOMAINS}
    jsd_rows = []
    for i, a in enumerate(DOMAINS):
        for b in DOMAINS[i + 1:]:
            jsd_rows.append({
                "domain_a": a, "domain_b": b,
                "jsd_bits": round(js_divergence(counts[a], counts[b]), 4),
                "n_a": int((df.domain == a).sum()),
                "n_b": int((df.domain == b).sum()),
            })
    jsd = pd.DataFrame(jsd_rows)
    jsd.to_csv(RESULTS / "domain_jsd.csv", index=False)
    print("JSD word unigrams:\n", jsd.to_string(index=False), flush=True)
    jsd_map = {(r.domain_a, r.domain_b): r.jsd_bits for r in jsd.itertuples()}
    jsd_map.update({(b, a): v for (a, b), v in list(jsd_map.items())})

    # ------------------------- 2) JSD vs single-source transfer performance
    src = pd.read_csv(RESULTS / "ablation_sources.csv")
    src = src[src.features == "word"].copy()
    src["jsd"] = [jsd_map[(t, s)] for t, s in zip(src.target, src.source)]
    src.to_csv(RESULTS / "domain_jsd_vs_transfer.csv", index=False)
    rho, p = spearmanr(src["jsd"], src["macro_f1"])
    print(f"Spearman JSD vs single-source word macro-F1: rho={rho:.3f} p={p:.4f}",
          flush=True)

    # ------------------------------------ 3) adaptive source weighting
    rows, run_rows = [], []
    for target in DOMAINS:
        te_all = df[df.domain == target].reset_index(drop=True)
        y_all = te_all["label"].to_numpy()
        sources = [d for d in DOMAINS if d != target]
        probs, info = {}, {}
        for source in sources:
            tr = df[df.domain == source].reset_index(drop=True)
            drop = cross_src.get((target, source), set())
            if drop:
                tr = tr[~tr["orig"].isin(drop)].reset_index(drop=True)
            vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                  max_features=200_000, sublinear_tf=True,
                                  token_pattern=r"(?u)\b\w+\b")
            A = vec.fit_transform(tr["text"].astype(str))
            B = vec.transform(te_all["text"].astype(str))
            clf = LinearSVC(C=1.0).fit(A, tr["label"].to_numpy())
            probs[source] = model_probs(clf, B)
            info[source] = {
                "n_source": len(tr),
                "jsd": jsd_map[(target, source)],
            }
        jvals = np.array([info[s]["jsd"] for s in sources])
        weights = {"uniform": {s: 0.5 for s in sources}}
        for power in (1, 2):
            inv = 1.0 / (jvals ** power)
            w = inv / inv.sum()
            weights[f"p{power}"] = {s: float(wi) for s, wi in zip(sources, w)}
        print(f"[{target}] sources={sources} JSD={[info[s]['jsd'] for s in sources]} "
              f"w_p1={np.round([weights['p1'][s] for s in sources], 3)} "
              f"w_p2={np.round([weights['p2'][s] for s in sources], 3)}", flush=True)

        for rep in range(5):
            pool, test = train_test_split(
                te_all, test_size=0.2, stratify=te_all["label"],
                random_state=SEED + rep)
            pos = test.index.to_numpy()
            y = y_all[pos]
            variants = {
                f"single:{s}": probs[s][pos] for s in sources
            }
            variants["ensemble_uniform"] = sum(
                probs[s][pos] for s in sources) / len(sources)
            for power in (1, 2):
                variants[f"ensemble_adaptive_jsd_p{power}"] = sum(
                    weights[f"p{power}"][s] * probs[s][pos] for s in sources)
            for name, pr in variants.items():
                acc, f1, mcc = metrics(y, pr)
                run_rows.append({"target": target, "repeat": rep,
                                 "method": name, "accuracy": round(acc, 4),
                                 "macro_f1": round(f1, 4), "mcc": round(mcc, 4)})

        methods = ([f"single:{s}" for s in sources]
                   + ["ensemble_uniform"] +
                   [f"ensemble_adaptive_jsd_p{p}" for p in (1, 2)])
        for name in methods:
            r = pd.DataFrame([x for x in run_rows
                              if x["target"] == target and x["method"] == name])
            if name.startswith("ensemble_adaptive_jsd_p"):
                power = name[-1]
                wtext = ";".join(
                    f"{s}={weights[f'p{power}'][s]:.3f}" for s in sources)
            elif name == "ensemble_uniform":
                wtext = ";".join(f"{s}=0.500" for s in sources)
            else:
                wtext = ""
            rows.append({
                "target": target, "method": name,
                "accuracy": round(r.accuracy.mean(), 4),
                "macro_f1": round(r.macro_f1.mean(), 4),
                "f1_std": round(r.macro_f1.std(), 4),
                "mcc": round(r.mcc.mean(), 4),
                "weights": wtext,
            })

    runs = pd.DataFrame(run_rows)
    runs.to_csv(RESULTS / "adaptive_source_runs.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "adaptive_source_results.csv", index=False)
    print("\nAdaptive source weighting (mean of 5 repeated target splits):")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

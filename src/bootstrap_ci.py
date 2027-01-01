"""Paired bootstrap confidence intervals for the few-shot improvement.

For every target domain we compare the shot=0 model with the shot=k model on the
*same* test items:

    Delta = macro-F1(k shots) - macro-F1(0 shots)

Resampling is over test items (paired), 1000 replicates, percentile CI.  Only
five repetitions exist, so the exact Wilcoxon test cannot reach p < 0.05
(minimum two-sided p for n=5 is 0.0625); the item-level bootstrap CI is
therefore the primary evidence for the few-shot effect.

Writes results/bootstrap_ci.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

RNG = np.random.default_rng(42)
N_BOOT = 1000
SHOTS = (5, 25, 100, 500)
N_CLASSES = 3


def macro_f1_fast(y: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 for labels {0,1,2} from a 3x3 confusion matrix."""
    cm = np.bincount(y * N_CLASSES + p, minlength=N_CLASSES ** 2).reshape(
        N_CLASSES, N_CLASSES)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    present = cm.sum(1) > 0
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)
    return float(f1[present].mean()) if present.any() else 0.0


def main() -> None:
    preds = pd.read_csv(RESULTS / "lodo_predictions.csv.gz")
    rows = []

    for target in sorted(preds.target.unique()):
        t = preds[preds.target == target]
        # models reported in the paper: the best 0-shot model and the combined one
        shot0 = t[t.shot == 0].groupby("model")["y"].size().index.tolist()
        scores = {}
        for m in shot0:
            g = t[(t.model == m) & (t.shot == 0) & (t.repeat == 0)]
            scores[m] = macro_f1_fast(g["y"].to_numpy(), g["pred"].to_numpy())
        best = max(scores, key=scores.get)
        models = sorted({best, "SVC-char+word"})

        for model in models:
            m = t[t.model == model]
            for rep in sorted(m.repeat.unique()):
                a = m[(m.shot == 0) & (m.repeat == rep)].sort_values("idx")
                if not len(a):
                    continue
                y = a["y"].to_numpy(dtype=np.int64)
                p0 = a["pred"].to_numpy(dtype=np.int64)
                for shot in SHOTS:
                    b = m[(m.shot == shot) & (m.repeat == rep)].sort_values("idx")
                    if len(b) != len(a) or not np.array_equal(
                            b["y"].to_numpy(dtype=np.int64), y):
                        continue
                    pk = b["pred"].to_numpy(dtype=np.int64)
                    deltas = np.empty(N_BOOT)
                    for i in range(N_BOOT):
                        idx = RNG.integers(0, len(y), len(y))
                        deltas[i] = (macro_f1_fast(y[idx], pk[idx])
                                     - macro_f1_fast(y[idx], p0[idx]))
                    rows.append({
                        "target": target, "model": model, "shot": shot,
                        "repeat": rep, "n_test": len(y),
                        "f1_base": round(macro_f1_fast(y, p0), 4),
                        "f1_shot": round(macro_f1_fast(y, pk), 4),
                        "delta": round(float(deltas.mean()), 4),
                        "ci_low": round(float(np.percentile(deltas, 2.5)), 4),
                        "ci_high": round(float(np.percentile(deltas, 97.5)), 4),
                        "p_boot": round(float((deltas <= 0).mean()), 4),
                    })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "bootstrap_ci.csv", index=False)
    summ = (out.groupby(["target", "shot"])
               .agg(delta=("delta", "mean"), ci_low=("ci_low", "min"),
                    ci_high=("ci_high", "max"), p_boot=("p_boot", "max"))
               .round(4).reset_index())
    print(summ.to_string(index=False))
    print(f"\n{len(out)} rows -> results/bootstrap_ci.csv")


if __name__ == "__main__":
    main()

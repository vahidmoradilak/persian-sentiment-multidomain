# -*- coding: utf-8 -*-
"""Hierarchical paired bootstrap for the few-shot gain (reviewer revision).

Two sources of uncertainty are resampled together:
  1. the five independent training/test repetitions (repeats, sampled with
     replacement), and
  2. the test items within each selected repetition (paired item resampling:
     the same resampled indices are used for shot=0 and shot=k).

Delta = macro-F1(k shots) - macro-F1(0 shots), averaged over the five drawn
repetitions.  10,000 hierarchical replicates; percentile 95% CI; two-sided
bootstrap sign p-value min(1, 2 * (1 + #{Delta <= 0}) / (N_BOOT + 1)).

Writes results/bootstrap_ci_hier.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

N_BOOT = 10000
SHOTS = (5, 25, 100, 500)
N_CLASSES = 3
RNG = np.random.default_rng(42)


def macro_f1_fast(y: np.ndarray, p: np.ndarray) -> float:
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
    # models kept from the original table: SVC-char+word everywhere, plus the
    # best single 0-shot model on SnappFood (SVC-word)
    combos = [("deepsentipers", "SVC-word"),
              ("digikala", "SVC-char+word"),
              ("snappfood", "SVC-char+word"),
              ("snappfood", "SVC-word")]

    for target, model in combos:
        t = preds[(preds.target == target) & (preds.model == model)]
        for shot in SHOTS:
            base, shot_data, per_rep = {}, {}, []
            for rep in sorted(t.repeat.unique()):
                a = t[(t.shot == 0) & (t.repeat == rep)].sort_values("idx")
                b = t[(t.shot == shot) & (t.repeat == rep)].sort_values("idx")
                if not len(a) or len(a) != len(b):
                    continue
                y = a["y"].to_numpy(dtype=np.int64)
                if not np.array_equal(y, b["y"].to_numpy(dtype=np.int64)):
                    continue
                base[rep] = (y, a["pred"].to_numpy(dtype=np.int64))
                shot_data[rep] = b["pred"].to_numpy(dtype=np.int64)
                per_rep.append(macro_f1_fast(y, shot_data[rep])
                               - macro_f1_fast(y, base[rep][1]))
            reps = sorted(base)
            if len(reps) < 2:
                continue
            delta_mean = float(np.mean(per_rep))
            boots = np.empty(N_BOOT)
            for i in range(N_BOOT):
                chosen = RNG.choice(reps, size=len(reps), replace=True)
                vals = []
                for r in chosen:
                    y, p0 = base[r]
                    n = len(y)
                    idx = RNG.integers(0, n, n)
                    vals.append(macro_f1_fast(y[idx], shot_data[r][idx])
                                - macro_f1_fast(y[idx], p0[idx]))
                boots[i] = np.mean(vals)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p_one = (1 + int((boots <= 0).sum())) / (N_BOOT + 1)
            p_two = min(1.0, 2 * p_one)
            rows.append({
                "target": target, "model": model, "shot": shot,
                "n_repeats": len(reps), "n_test": len(base[reps[0]][0]),
                "delta": round(delta_mean, 4),
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "p_boot": round(p_two, 4),
            })
            print(f"[{target}][{model}][k={shot}] delta={delta_mean:+.4f} "
                  f"CI=[{lo:+.4f},{hi:+.4f}] p={p_two:.4f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "bootstrap_ci_hier.csv", index=False)
    print(f"\n{len(out)} rows -> results/bootstrap_ci_hier.csv")


if __name__ == "__main__":
    main()

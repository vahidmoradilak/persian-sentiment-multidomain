# -*- coding: utf-8 -*-
"""Add multiple-comparison adjustments and effect sizes to the 309 tests.

Reads results/significance_tests.csv and writes
results/significance_tests_extended.csv with:
  * n_pairs for McNemar rows (constant test-fold size per target),
  * paired accuracy difference (a-only minus b-only)/n_pairs for McNemar,
  * mean F1(shot) - F1(0) across the five repeats for Wilcoxon rows,
  * Benjamini-Hochberg q and Bonferroni adjusted p computed over the whole
    family of 309 reported tests (the same convention as the paper's counts),
  * flags significant at 0.05 for raw / BH / Bonferroni.

Writes results/significance_summary.csv with one row per test family.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

N_TEST = {"snappfood": 13979, "digikala": 12581, "deepsentipers": 1059}
N_TEST_IN = {"snappfood": 69937, "digikala": 62905, "deepsentipers": 5323}


def bh_q(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q_sorted = p[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def main() -> None:
    sig = pd.read_csv(RESULTS / "significance_tests.csv")
    runs = pd.read_csv(RESULTS / "lodo_runs.csv")
    n = len(sig)
    p = sig["p_value"].to_numpy(dtype=float)
    sig["bh_q_global"] = bh_q(p)
    sig["bonferroni_p_global"] = np.minimum(1.0, p * n)
    sig["sig_bh"] = sig["bh_q_global"] < 0.05
    sig["sig_bonferroni"] = sig["bonferroni_p_global"] < 0.05

    n_pairs, eff, eff_type = [], [], []
    for r in sig.itertuples(index=False):
        if r.test == "mcnemar":
            npair = (N_TEST_IN if r.experiment == "in-domain" else N_TEST)[r.target]
            b, c = float(r.discordant_a_only), float(r.discordant_b_only)
            n_pairs.append(int(npair))
            eff.append((b - c) / npair)
            eff_type.append("paired_accuracy_diff")
        else:
            shot = int(r.shot)
            model = r.model_a.split("@")[0]
            base = runs[(runs.target == r.target) & (runs.model == model) &
                        (runs.shot == 0)].sort_values("repeat")["macro_f1"].to_numpy()
            cur = runs[(runs.target == r.target) & (runs.model == model) &
                       (runs.shot == shot)].sort_values("repeat")["macro_f1"].to_numpy()
            n_pairs.append(int(len(base)))
            eff.append(float(np.mean(cur - base)))
            eff_type.append("mean_delta_macro_f1")
    sig["n_pairs"] = n_pairs
    sig["effect_size"] = np.round(eff, 6)
    sig["effect_size_type"] = eff_type
    sig.to_csv(RESULTS / "significance_tests_extended.csv", index=False)

    rows = []
    for exp, g in sig.groupby("experiment", sort=False):
        rows.append({
            "experiment": exp,
            "test": g["test"].iloc[0],
            "n_tests": len(g),
            "raw_sig": int((g.p_value < 0.05).sum()),
            "bh_sig": int(g.sig_bh.sum()),
            "bonferroni_sig": int(g.sig_bonferroni.sum()),
            "p_min": float(g.p_value.min()),
            "p_median": float(g.p_value.median()),
            "p_max": float(g.p_value.max()),
            "effect_median": float(g.effect_size.median()),
            "effect_min": float(g.effect_size.min()),
            "effect_max": float(g.effect_size.max()),
            "effect_type": g.effect_size_type.iloc[0],
            "n_pairs_min": int(g.n_pairs.min()),
            "n_pairs_max": int(g.n_pairs.max()),
        })
    summ = pd.DataFrame(rows)
    # add total row freely (global adjustments already applied above)
    total = {
        "experiment": "ALL", "test": "mixed", "n_tests": n,
        "raw_sig": int((sig.p_value < 0.05).sum()),
        "bh_sig": int(sig.sig_bh.sum()),
        "bonferroni_sig": int(sig.sig_bonferroni.sum()),
        "p_min": float(sig.p_value.min()),
        "p_median": float(sig.p_value.median()),
        "p_max": float(sig.p_value.max()),
        "effect_median": np.nan, "effect_min": np.nan, "effect_max": np.nan,
        "effect_type": "mixed", "n_pairs_min": int(sig.n_pairs.min()),
        "n_pairs_max": int(sig.n_pairs.max()),
    }
    summ = pd.concat([summ, pd.DataFrame([total])], ignore_index=True)
    summ.to_csv(RESULTS / "significance_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))
    print("\nMcNemar effect by model family:")
    m = sig[sig.test == "mcnemar"]
    print(m.groupby(["experiment", "model_a"]).agg(
        n=("p_value", "size"), raw=("p_value", lambda s: int((s < .05).sum())),
        bh=("sig_bh", "sum"), bonf=("sig_bonferroni", "sum"),
        eff_med=("effect_size", "median"),
        eff_min=("effect_size", "min"), eff_max=("effect_size", "max")
    ).to_string())


if __name__ == "__main__":
    main()

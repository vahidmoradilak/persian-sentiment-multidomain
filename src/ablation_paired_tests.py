# -*- coding: utf-8 -*-
"""Paired per-fold tests for preprocessing ablations.

The ablation grid uses one seed and five folds.  For every ablated
configuration we pair its Macro-F1 with the default configuration on the
same (domain, fold, feature representation) and run an exact two-sided
Wilcoxon signed-rank test on the five differences.  Five pairs give a minimum
two-sided p of 0.0625 when all differences have the same sign, so these tests
are deliberately reported as underpowered/descriptive alongside the effect
size (mean paired Delta-Macro-F1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def exact_wilcoxon(d: np.ndarray) -> tuple[float, str]:
    d = np.asarray(d, dtype=float)
    if not np.any(d):
        return 1.0, "all_zero_difference"
    try:
        res = wilcoxon(d, alternative="two-sided", method="exact")
        return float(res.pvalue), "exact_wilcoxon_signed_rank"
    except Exception as exc:  # zero_method default handles zeros; fallback
        return float("nan"), f"failed:{type(exc).__name__}"


def main() -> None:
    runs = pd.read_csv(RESULTS / "ablation_runs.csv")
    rows = []
    full = runs[runs.config == "full (default)"]
    for (domain, features), fg in full.groupby(["domain", "features"]):
        fg = fg.sort_values("fold").reset_index(drop=True)
        for cfg, cg in runs[runs.domain == domain].groupby("config"):
            if cfg == "full (default)":
                continue
            if set(cg.features) != {"word", "char"}:
                continue
            sg = (cg[cg.features == features].sort_values("fold")
                  .reset_index(drop=True))
            if len(sg) != len(fg) or not np.array_equal(
                    sg.fold.to_numpy(), fg.fold.to_numpy()):
                continue
            d = (sg.macro_f1.to_numpy() - fg.macro_f1.to_numpy())
            p, ptype = exact_wilcoxon(d)
            rows.append({
                "config": cfg, "domain": domain, "features": features,
                "n_pairs": int(len(d)),
                "mean_delta_macro_f1": round(float(np.mean(d)), 6),
                "sd_delta_macro_f1": round(float(np.std(d, ddof=1)), 6)
                if len(d) > 1 else np.nan,
                "median_delta_macro_f1": round(float(np.median(d)), 6),
                "n_positive": int((d > 0).sum()),
                "n_negative": int((d < 0).sum()),
                "n_zero": int((d == 0).sum()),
                "wilcoxon_stat": float(wilcoxon(d, alternative="two-sided",
                                                 method="exact").statistic)
                if ptype.startswith("exact") else np.nan,
                "p_two_sided": round(p, 6) if np.isfinite(p) else np.nan,
                "test": ptype,
                "fold_differences": ";".join(f"{x:+.6f}" for x in d),
            })
    out = pd.DataFrame(rows)
    # Holm correction across the descriptive family of all ablation contrasts
    if len(out):
        order = np.argsort(out.p_two_sided.fillna(1.0).to_numpy())
        m = len(out)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (m - rank) * float(out.p_two_sided.iloc[idx]))
            running = max(running, val)
            adj[idx] = running
        out["p_holm_all_ablation"] = np.round(adj, 6)
    out.to_csv(RESULTS / "ablation_paired_tests.csv", index=False)
    key = out[((out.config == "no-hazm-normaliser") &
               (out.domain == "deepsentipers")) |
              ((out.config == "no-arabic-chars") &
               (out.domain == "deepsentipers")) |
              ((out.config == "with-stopwords") &
               (out.domain == "digikala"))]
    print(key.to_string(index=False))
    print(f"wrote {len(out)} rows to ablation_paired_tests.csv")


if __name__ == "__main__":
    main()

"""Statistical significance tests for the two experiment families.

* McNemar (exact, binomial) between two models evaluated on the *same* test split
* Wilcoxon signed-rank between two models across the independent repeats

Writes results/significance_tests.csv plus a markdown table ready for the paper.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

ALPHA = 0.05


def mcnemar_p(y_true: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Exact McNemar p-value; also returns the discordant counts."""
    a_ok, b_ok = a == y_true, b == y_true
    x = int(np.sum(a_ok & ~b_ok))
    y = int(np.sum(~a_ok & b_ok))
    if x + y == 0:
        return 1.0, x, y
    return float(binomtest(min(x, y), x + y, 0.5).pvalue), x, y


def _f1_macro(y, p, labels):
    from sklearn.metrics import f1_score
    return f1_score(y, p, average="macro", labels=labels, zero_division=0)


def in_domain_tests(baseline: str = "SVC-word") -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "baselines_folds.csv")
    preds = pd.read_csv(RESULTS / "baselines_predictions.csv.gz")
    rows = []
    for (domain, seed), _ in preds.groupby(["domain", "seed"]):
        pass
    for domain in sorted(preds.domain.unique()):
        p = preds[preds.domain == domain]
        base = p[p.model == baseline]
        for model in sorted(p.model.unique()):
            if model == baseline:
                continue
            # pair predictions by their position within the identical test fold
            for seed, grp in p.groupby("seed"):
                a = grp[grp.model == model].sort_values("idx")
                b = base[base.seed == seed].sort_values("idx")
                y, pa, pb = a["y"].to_numpy(), a["pred"].to_numpy(), b["pred"].to_numpy()
                pval, x, yy = mcnemar_p(y, pa, pb)
                rows.append({
                    "experiment": "in-domain", "target": domain,
                    "model_a": model, "model_b": baseline,
                    "discordant_a_only": x, "discordant_b_only": yy,
                    "test": "mcnemar", "p_value": round(pval, 5),
                    "significant": bool(pval < ALPHA),
                })
    return pd.DataFrame(rows)


def lodo_tests() -> pd.DataFrame:
    runs = pd.read_csv(RESULTS / "lodo_runs.csv")
    preds = pd.read_csv(RESULTS / "lodo_predictions.csv.gz")
    labels_all = {0, 1, 2}
    rows = []

    # --- McNemar between models on identical target test splits
    for target in sorted(preds.target.unique()):
        p = preds[preds.target == target]
        for shot in sorted(p.shot.unique()):
            ps = p[p.shot == shot]
            base = ps[ps.model == "SVC-word"]
            for model in sorted(ps.model.unique()):
                if model == "SVC-word":
                    continue
                for rep, grp in ps.groupby("repeat"):
                    a = grp[grp.model == model].sort_values("idx")
                    b = base[base.repeat == rep].sort_values("idx")
                    y, pa, pb = (a["y"].to_numpy(), a["pred"].to_numpy(),
                                 b["pred"].to_numpy())
                    pval, x, yy = mcnemar_p(y, pa, pb)
                    rows.append({
                        "experiment": "LODO-mcnemar", "target": target,
                        "model_a": model, "model_b": "SVC-word",
                        "shot": shot, "discordant_a_only": x,
                        "discordant_b_only": yy, "test": "mcnemar",
                        "p_value": round(pval, 5),
                        "significant": bool(pval < ALPHA),
                    })

    # --- Wilcoxon across repeats: does adding k shots change the mean?
    for target in sorted(runs.target.unique()):
        r = runs[runs.target == target]
        for model in sorted(r.model.unique()):
            rm = r[r.model == model]
            for shot in sorted(rm.shot.unique()):
                if shot == 0:
                    continue
                a = rm[rm.shot == 0].sort_values("repeat")["macro_f1"].to_numpy()
                b = rm[rm.shot == shot].sort_values("repeat")["macro_f1"].to_numpy()
                n = min(len(a), len(b))
                if n < 5 or np.allclose(a[:n] - b[:n], 0):
                    pval = 1.0
                else:
                    pval = float(wilcoxon(a[:n], b[:n]).pvalue)
                rows.append({
                    "experiment": "LODO-fewshot", "target": target,
                    "model_a": f"{model}@{shot}shot", "model_b": f"{model}@0shot",
                    "shot": shot, "n_pairs": n, "test": "wilcoxon",
                    "p_value": round(pval, 5),
                    "significant": bool(pval < ALPHA),
                })
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    """Minimal markdown table writer (avoids the optional `tabulate` dependency)."""
    d = df.head(max_rows)
    cols = list(d.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v)
                                    for v in r.tolist()) + " |")
    if len(df) > max_rows:
        out.append(f"\n... {len(df) - max_rows} more rows in significance_tests.csv")
    return "\n".join(out)


def main() -> None:
    frames = [in_domain_tests(), lodo_tests()]
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(RESULTS / "significance_tests.csv", index=False)

    lines = ["# Statistical significance tests\n",
             "McNemar (exact binomial) is used for models compared on the same test "
             "split; Wilcoxon signed-rank compares the independent repeats of the "
             "few-shot study. alpha = 0.05.\n"]
    for exp in out.experiment.unique():
        lines.append(f"\n## {exp}\n")
        lines.append(_md_table(out[out.experiment == exp]))
    (RESULTS / "significance_tables.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(out)} tests written to results/significance_tests.csv")
    print(f"significant at alpha={ALPHA}: {int(out.significant.sum())}")


if __name__ == "__main__":
    main()

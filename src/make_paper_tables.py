"""Aggregate every experiment output into the tables used in the article.

Writes results/paper_tables.md (numbered, paper-ready) and
results/paper_numbers.json (machine readable, so the text of the article can
quote exact numbers).

Note: the paper_tables.md / paper_numbers.json committed to results/ are the
frozen article-review snapshot and are NOT reproduced byte-for-byte by this
script.  In particular, the frozen SnappFood LODO/few-shot macro-F1 uses the
unified 3-class convention (absent neutral class = 0, i.e. 2/3 of the
present-class value stored in lodo_summary.csv), a few last-decimal cells come
from a later rerun of the LODO / single-source transfer experiments, and the
frozen Table 5 lists 9 of the 11 ablation configs present in
ablation_summary.csv (it omits no-urls and no-mentions).  Copy the committed
files aside before running this script if you want to keep them.  See the
README section "Reproducing the results" for details.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

DOMAIN_FA = {
    "digikala": "Digikala (e-commerce)",
    "snappfood": "SnappFood (food delivery)",
    "deepsentipers": "DeepSentiPers (digital opinions)",
}


def _md(df: pd.DataFrame, floatfmt="%.4f") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt % v)
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(out)


def _pm(mean: float, std: float, fmt="%.3f") -> str:
    if pd.isna(std) or std == 0:
        return fmt % mean
    return (fmt + "±" + "%.3f") % (mean, std)


def main() -> None:
    lines: list[str] = ["# نتایج قابل استفاده در مقاله\n"]
    numbers: dict[str, object] = {}

    # ---------------------------------------------------------- dataset table
    audit = json.loads((RESULTS / "data_audit.json").read_text(encoding="utf-8"))
    unified = pd.read_csv(ROOT / "data_processed" / "unified.csv")
    rows = []
    for dom in ["snappfood", "digikala", "deepsentipers"]:
        a = audit[dom]
        sub = unified[unified.domain == dom]
        name = {0: "neg", 1: "neu", 2: "pos"}
        # label dist on the text-deduped set actually used by baselines
        sub_dedup = sub.drop_duplicates(subset=["text"])
        lab = ", ".join(f"{name.get(int(k),k)}:{int(v)}" for k, v in sub_dedup["label"].value_counts().sort_index().items())
        rows.append({"domain": DOMAIN_FA[dom],
                     "n (unified rows)": int(len(sub)),
                     "n (analyzed, text-unique)": int(len(sub_dedup)),
                     "labels (unified)": lab,
                     "median chars": a["text_len"]["median"],
                     "raw duplicate texts (audit)": int(a["duplicate_texts"]),
                     "removed duplicate rows": int(len(sub) - len(sub_dedup))})
    lines.append("\n## Table 1. Corpus description (unified corpus and analysis set)\n")
    lines.append(_md(pd.DataFrame(rows), "%.0f").replace("±", "+/-"))
    numbers["corpus"] = rows

    # ------------------------------------------------------- in-domain results
    b = pd.read_csv(RESULTS / "baselines_summary.csv")
    emb_path = RESULTS / "baselines_embed.csv"
    if emb_path.exists():
        b = pd.concat([b, pd.read_csv(emb_path)], ignore_index=True)
        # keep the families together and the strongest model first inside a family
        b = b.sort_values(["domain", "macro_f1"], ascending=[True, False])
    rows = []
    for dom in ["snappfood", "digikala", "deepsentipers"]:
        for _, r in b[b.domain == dom].iterrows():
            rows.append({
                "domain": DOMAIN_FA[dom], "model": r["model"],
                "accuracy": _pm(r["accuracy"], r["acc_std"]),
                "macro-F1": _pm(r["macro_f1"], r["f1_std"]),
                "MCC": "%.3f" % r["mcc"],
            })
    lines.append("\n## Table 2. In-domain baselines (5-fold x 3 seeds, mean ± std)\n")
    lines.append(_md(pd.DataFrame(rows)))
    numbers["in_domain"] = b.to_dict(orient="records")

    # ------------------------------------------------------------- LODO table
    l = pd.read_csv(RESULTS / "lodo_summary.csv")
    rows = []
    for tgt in ["snappfood", "digikala", "deepsentipers"]:
        sub = l[(l.target == tgt) & (l.shot == 0)]
        best = sub.loc[sub["macro_f1"].idxmax()] if len(sub) else None
        rows.append({"target domain": DOMAIN_FA[tgt],
                     "best model (0-shot)": None if best is None else best["model"],
                     "accuracy": None if best is None else "%.3f" % best["accuracy"],
                     "macro-F1": None if best is None else "%.3f" % best["macro_f1"],
                     "MCC": None if best is None else "%.3f" % best["mcc"]})
    lines.append("\n## Table 3. Zero-shot leave-one-domain-out transfer\n")
    lines.append(_md(pd.DataFrame(rows)))
    numbers["lodo_zero_shot"] = rows

    # -------------------------------------------------- few-shot learning curve
    rows = []
    for tgt in ["snappfood", "digikala", "deepsentipers"]:
        sub = l[(l.target == tgt) & (l.model == "SVC-char+word")]
        for shot in [0, 5, 25, 100, 500]:
            s = sub[sub.shot == shot]
            if not len(s):
                continue
            r = s.iloc[0]
            rows.append({"target": DOMAIN_FA[tgt], "k (per class)": shot,
                         "accuracy": _pm(r["accuracy"], r["acc_std"]),
                         "macro-F1": _pm(r["macro_f1"], r["f1_std"])})
    lines.append("\n## Table 4. Few-shot transfer curve (SVC char+word)\n")
    lines.append(_md(pd.DataFrame(rows)))
    numbers["fewshot"] = rows

    # ------------------------------------------------------------- ablations
    p = RESULTS / "ablation_summary.csv"
    if p.exists():
        df = pd.read_csv(p)
        # compact layout: one row per config, one column per domain × feature space
        df["cell"] = df["accuracy"].map(lambda v: "%.4f" % v)
        wide = df.pivot_table(index="config", columns=["domain", "features"],
                              values="macro_f1", aggfunc="mean")
        wide.columns = [f"{d}-{f}" for d, f in wide.columns]
        order = ["deepsentipers-char", "deepsentipers-word",
                 "digikala-char", "digikala-word",
                 "snappfood-char", "snappfood-word"]
        wide = wide[[c for c in order if c in wide.columns]]
        wide = wide.round(4).reset_index()
        wide.columns = ["config"] + [f"macro-F1 {c}" for c in wide.columns[1:]]
        lines.append("\n## Table 5. Preprocessing ablation (macro-F1, 5-fold CV)\n")
        lines.append(_md(wide))
        numbers["ablation"] = wide.to_dict(orient="records")

    # -------------------------------------------------- significance (summary)
    p = RESULTS / "significance_tests.csv"
    if p.exists():
        sig = pd.read_csv(p)
        # McNemar is paired/item-level (informative). Wilcoxon over only 5 paired
        # few-shot runs is underpowered by design; Table 7 gives the item-level
        # bootstrap evidence for few-shot gains.
        mcn = sig[sig["test"] == "mcnemar"]
        rows = []
        for (exp, test, ma, mb), g in mcn.groupby(["experiment", "test",
                                                   "model_a", "model_b"]):
            rows.append({
                "experiment": exp, "test": test, "model A": ma, "model B": mb,
                "n": len(g), "n significant": int(g["significant"].sum()),
                "targets": ", ".join(sorted(g["target"].unique())),
            })
        summ = pd.DataFrame(rows)
        lines.append("\n## Table 6. McNemar significance tests (paired, alpha = 0.05)\n")
        lines.append(_md(summ))
        numbers["significance"] = {
            "mcnemar_rows": summ.to_dict(orient="records"),
            "total_tests": int(len(sig)),
            "total_significant": int(sig["significant"].sum()),
            "mcnemar_total": int(len(mcn)),
            "mcnemar_significant": int(mcn["significant"].sum()),
            "note": "Few-shot Wilcoxon rows omitted from table; see Table 7 bootstrap.",
        }

    # ---------------------------------------------------------- bootstrap CIs
    p = RESULTS / "bootstrap_ci.csv"
    if p.exists():
        bs = pd.read_csv(p)
        bs = (bs.groupby(["target", "model", "shot"], sort=False)
                .agg(delta=("delta", "mean"), ci_low=("ci_low", "min"),
                     ci_high=("ci_high", "max"), p_boot=("p_boot", "max"))
                .round(4).reset_index())
        bs = bs.rename(columns={"delta": "d macro-F1", "ci_low": "CI low",
                                "ci_high": "CI high", "p_boot": "p (bootstrap)"})
        lines.append("\n## Table 7. Paired bootstrap of the few-shot gain "
                     "(Delta macro-F1 vs 0-shot, 1000 replicates)\n")
        lines.append(_md(bs))
        numbers["bootstrap"] = bs.to_dict(orient="records")

    # -------------------------------------------------------- interpretation
    ip = RESULTS / "interpretation_all.json"
    if not ip.exists():
        ip = RESULTS / "interpretation.json"
    if ip.exists():
        inter = json.loads(ip.read_text(encoding="utf-8"))
        if "domain" in inter:          # single-domain fallback
            inter = {inter["domain"]: inter}
        lines.append("\n## Table 8. Occlusion and negation behaviour\n")
        rows = []
        for dom, d in inter.items():
            occ = d.get("occlusion", {})
            neg = d.get("negation", {})
            row = {"domain": dom, "n test": d.get("n_test")}
            for g in ("negation", "intensifier", "emoji"):
                o = occ.get(g, {})
                if o.get("changed_predictions") is not None:
                    row[f"{g}: changed"] = o["changed_predictions"]
                    row[f"{g}: dAcc"] = round(o["acc_after"] - o["acc_before"], 4)
                else:
                    row[f"{g}: changed"] = 0
                    row[f"{g}: dAcc"] = 0.0
            row["acc w/ negation"] = neg.get("acc_negated")
            row["acc w/o negation"] = neg.get("acc_other")
            rows.append(row)
        lines.append(_md(pd.DataFrame(rows), "%.4f"))
        numbers["interpretation"] = inter

    # -------------------------------------------------- transformer (ALBERT-fa)
    p = RESULTS / "transformer_results.csv"
    if p.exists():
        tr = pd.read_csv(p)
        tr = tr.rename(columns={"macro_f1": "macro-F1"})
        tr["domain"] = tr["domain"].map(lambda d: DOMAIN_FA.get(d, d))
        order = {v: i for i, v in enumerate(DOMAIN_FA.values())}
        tr = tr.sort_values("domain", key=lambda col: col.map(order))
        keep = [c for c in ["domain", "model", "n_train", "n_test", "epochs",
                            "accuracy", "macro-F1", "mcc", "fit_s"] if c in tr.columns]
        lines.append("\n## Table 9. Fine-tuned Persian transformer (ALBERT-fa) "
                     "on group-aware 80/20 splits (CPU-capped)\n")
        lines.append(_md(tr[keep]))
        numbers["transformer"] = tr.to_dict(orient="records")

    # ------------------------------------------------------ label granularity
    p = RESULTS / "ablation_labels.csv"
    if p.exists():
        lg = pd.read_csv(p)
        lg = lg.rename(columns={"macro_f1": "macro-F1"})
        lines.append("\n## Table 10. Label granularity on DeepSentiPers "
                     "(5 vs 3 vs 2 classes)\n")
        lines.append(_md(lg[["task", "features", "n", "accuracy", "macro-F1",
                             "mcc"]]))
        numbers["label_granularity"] = lg.to_dict(orient="records")

    # ----------------------------------------------------- source contribution
    p = RESULTS / "ablation_sources.csv"
    if p.exists():
        sc = pd.read_csv(p).rename(columns={"macro_f1": "macro-F1"})
        wide = sc.pivot_table(index="target", columns=["source", "features"],
                              values="macro-F1", aggfunc="mean").round(4)
        wide.columns = [f"{s}-{f}" for s, f in wide.columns]
        order = [c for c in ["digikala-word", "digikala-char",
                             "snappfood-word", "snappfood-char",
                             "deepsentipers-word", "deepsentipers-char"]
                 if c in wide.columns]
        wide = wide[order].reset_index()
        lines.append("\n## Table 11. Single-source transfer (macro-F1) — "
                     "contribution of each source domain\n")
        lines.append(_md(wide))
        numbers["source_contribution"] = sc.to_dict(orient="records")

    (RESULTS / "paper_tables.md").write_text("\n".join(lines), encoding="utf-8")
    (RESULTS / "paper_numbers.json").write_text(
        json.dumps(numbers, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote results/paper_tables.md and results/paper_numbers.json")
    print(f"({len(lines)} lines)")


if __name__ == "__main__":
    main()

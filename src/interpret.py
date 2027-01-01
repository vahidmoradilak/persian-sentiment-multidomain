"""Interpretability by occlusion (dependency-free replacement for SHAP).

Fits the linear baseline, then answers, on a held-out fold:

1. Which tokens are most indicative of each class (|coefficient| ranking)?
2. What happens to the prediction when a token *group* is deleted from a text?
3. How does accuracy behave on texts containing Persian negation markers?

Everything is saved to results/interpretation.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"

SEED = 42

NEGATION_MARKERS = [
    "نه", "نیست", "نبود", "نیستم", "نیستیم", "ندار", "نداره", "ندارم",
    "نمی", "نخواه", "نکنید", "نکن", "بدون", "بی", "قابل قبول نیست",
    "اصلا", "اصلاً", "اما", "ولی", "هرچند",
]
INTENSIFIERS = ["خیلی", "بسیار", "فوق", "واقعا", "واقعاً", "کاملا", "کاملاً", "اصلا", "اصلاً"]
EMOJI_TOKENS = ["\U0001f600", "\U0001f44d", "\U0001f44e", "\U0001f614", "\U0001f621"]


def _md_table(df: pd.DataFrame) -> str:
    """Minimal markdown table (tabulate is not installed in this environment)."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v)
                                    for v in r.tolist()) + " |")
    return "\n".join(out)


def _top_tokens(vec, clf, class_names, k=20):
    feat = np.array(vec.get_feature_names_out())
    out = {}
    coef = clf.coef_
    if coef.shape[0] == 1:          # binary problem: one hyperplane, two directions
        coef = np.vstack([-coef[0], coef[0]])
    for i, name in enumerate(class_names):
        if i >= coef.shape[0]:
            continue
        order = np.argsort(coef[i])[::-1][:k]
        out[name] = [(feat[j], float(coef[i][j])) for j in order]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="digikala")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--sample", type=int, default=3000,
                    help="test texts used for the occlusion probe")
    args = ap.parse_args()

    df = pd.read_csv(PROC / "unified.csv")
    df = df[df.domain == args.domain].drop_duplicates(subset=["text"]).reset_index(drop=True)
    y = df["label"].to_numpy()
    texts = df["text"].astype(str).to_numpy()

    tr, te = next(StratifiedKFold(args.folds, shuffle=True,
                                  random_state=args.seed).split(texts, y))
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                          sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    Xtr = vec.fit_transform([texts[i] for i in tr])
    clf = LinearSVC(C=1.0).fit(Xtr, y[tr])
    class_names = ["negative", "neutral", "positive"]

    y_te, txt_te = y[te], texts[te]
    base_pred = clf.predict(vec.transform(txt_te))

    # ---------------------------------------------------------------- 1. tokens
    top = _top_tokens(vec, clf, class_names, k=20)

    # ------------------------------------------------------------ 2. occlusion
    def delete_tokens(text: str, tokens: list[str]) -> str:
        for t in tokens:
            text = re.sub(rf"(?<!\S){re.escape(t)}(?!\S)", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    groups = {
        "negation": NEGATION_MARKERS,
        "intensifier": INTENSIFIERS,
        "emoji": EMOJI_TOKENS,
    }
    idx = np.random.default_rng(args.seed).choice(
        len(txt_te), size=min(args.sample, len(txt_te)), replace=False)

    occlusion = {}
    for gname, toks in groups.items():
        removed = np.array([delete_tokens(txt_te[i], toks) != txt_te[i] for i in idx])
        if removed.sum() == 0:
            occlusion[gname] = {"n_affected": 0}
            continue
        edited = [delete_tokens(txt_te[i], toks) for i in idx[removed]]
        new_pred = clf.predict(vec.transform(edited))
        old_pred = base_pred[idx[removed]]
        occlusion[gname] = {
            "n_affected": int(removed.sum()),
            "changed_predictions": int((new_pred != old_pred).sum()),
            "acc_before": float(accuracy_score(y_te[idx[removed]], old_pred)),
            "acc_after": float(accuracy_score(y_te[idx[removed]], new_pred)),
        }

    # --------------------------------------------------- 3. negation behaviour
    has_neg = np.array([any(re.search(rf"(?<!\S){re.escape(m)}(?!\S)", t) for m in NEGATION_MARKERS)
                        for t in txt_te])
    if has_neg.sum() > 0:
        neg_res = {
            "n_negated": int(has_neg.sum()),
            "acc_negated": float(accuracy_score(y_te[has_neg], base_pred[has_neg])),
            "acc_other": float(accuracy_score(y_te[~has_neg], base_pred[~has_neg])),
            "f1_negated": float(f1_score(y_te[has_neg], base_pred[has_neg],
                                         average="macro", zero_division=0)),
            "f1_other": float(f1_score(y_te[~has_neg], base_pred[~has_neg],
                                       average="macro", zero_division=0)),
        }
    else:
        neg_res = {"n_negated": 0}

    out = {
        "domain": args.domain,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "top_tokens": top,
        "occlusion": occlusion,
        "negation": neg_res,
    }
    (RESULTS / "interpretation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # accumulate one entry per domain so a single file holds all three domains
    all_path = RESULTS / "interpretation_all.json"
    all_data = {}
    if all_path.exists():
        try:
            all_data = json.loads(all_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            all_data = {}
    all_data[args.domain] = out
    all_path.write_text(json.dumps(all_data, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    lines = [f"# Interpretation ({args.domain})\n", "## Top tokens per class\n"]
    for c, toks in top.items():
        lines.append(f"**{c}**: " + ", ".join(f"`{t}`({w:+.2f})" for t, w in toks[:12]) + "\n")
    lines.append("\n## Occlusion (delete a token group -> prediction change)\n")
    lines.append(_md_table(pd.DataFrame(occlusion).T.reset_index()
                           .rename(columns={"index": "group"})))
    lines.append("\n\n## Negation behaviour\n")
    lines.append("```json\n" + json.dumps(neg_res, ensure_ascii=False, indent=2) + "\n```")
    (RESULTS / "interpretation.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({"top_negative": [t for t, _ in top["negative"][:8]],
                      "occlusion": occlusion, "negation": neg_res},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

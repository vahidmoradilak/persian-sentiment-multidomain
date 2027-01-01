# -*- coding: utf-8 -*-
"""Extended descriptive occlusion analysis for negation/intensifiers/emoji.

Reproduces the exact probe of interpret.py (same folds, seed, sample, marker
lists and exact whitespace-boundary deletion) and adds:
  * per-class accuracy before/after and fixed/broken prediction counts,
  * full-test per-class accuracy for texts with/without negation markers,
  * real, deterministic test-text examples (correct->wrong, wrong->correct,
    both correct, both wrong),
  * marker frequencies in the probe and in the affected texts.

Outputs
    results/interpretation_extended.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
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
INTENSIFIERS = ["خیلی", "بسیار", "فوق", "واقعا", "واقعاً", "کاملا", "کاملاً",
                "اصلا", "اصلاً"]
EMOJI_TOKENS = ["\U0001f600", "\U0001f44d", "\U0001f44e", "\U0001f614", "\U0001f621"]
CLASS_NAMES = {0: "negative", 1: "neutral", 2: "positive"}


def delete_tokens(text: str, tokens: list[str]) -> str:
    for t in tokens:
        text = re.sub(rf"(?<!\S){re.escape(t)}(?!\S)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def matched_markers(text: str, tokens: list[str]) -> list[str]:
    return [t for t in tokens if re.search(rf"(?<!\S){re.escape(t)}(?!\S)", text)]


def pick_example(cands, max_len=140):
    """Shortest readable example within max_len, deterministic."""
    short = [c for c in cands if len(c["text"]) <= max_len]
    pool = short or cands
    if not pool:
        return None
    pool = sorted(pool, key=lambda c: (len(c["text"]), c["text"]))
    c = pool[0]
    return {k: c[k] for k in ("text", "deleted_text", "y_true", "pred_before",
                              "pred_after", "conf_before", "conf_after",
                              "markers")}


def main() -> None:
    out = {}
    for domain in ("snappfood", "digikala", "deepsentipers"):
        df = pd.read_csv(PROC / "unified.csv")
        df = df[df.domain == domain].drop_duplicates(
            subset=["text"]).reset_index(drop=True)
        y = df["label"].to_numpy()
        texts = df["text"].astype(str).to_numpy()
        tr, te = next(StratifiedKFold(5, shuffle=True,
                                      random_state=SEED).split(texts, y))
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                              sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        Xtr = vec.fit_transform([texts[i] for i in tr])
        clf = LinearSVC(C=1.0).fit(Xtr, y[tr])
        y_te, txt_te = y[te], texts[te]
        base_pred = clf.predict(vec.transform(txt_te))
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(txt_te), size=min(3000, len(txt_te)), replace=False)

        dom_out = {"n_train": int(len(tr)), "n_test": int(len(te)),
                   "probe_size": int(len(idx)), "occlusion": {}}
        for gname, toks in (("negation", NEGATION_MARKERS),
                            ("intensifier", INTENSIFIERS),
                            ("emoji", EMOJI_TOKENS)):
            removed = np.array([delete_tokens(txt_te[i], toks) != txt_te[i]
                                for i in idx])
            n_aff = int(removed.sum())
            if n_aff == 0:
                dom_out["occlusion"][gname] = {"n_affected": 0}
                continue
            aff_pos = idx[removed]
            edited = [delete_tokens(txt_te[i], toks) for i in aff_pos]
            new_scores = clf.decision_function(vec.transform(edited))
            old_scores = clf.decision_function(vec.transform(txt_te[aff_pos]))
            classes = clf.classes_
            if new_scores.ndim == 1:  # binary (SnappFood): score for classes_[1]
                pad = lambda s: np.column_stack([-s, s])  # noqa: E731
                new_scores, old_scores = pad(new_scores), pad(old_scores)
            new_idx = new_scores.argmax(axis=1)
            old_idx = old_scores.argmax(axis=1)
            new_pred, old_pred = classes[new_idx], classes[old_idx]
            old_pred = base_pred[aff_pos]
            yy = y_te[aff_pos]
            conf_before = old_scores[np.arange(len(aff_pos)), old_idx]
            conf_after = new_scores[np.arange(len(aff_pos)), new_idx]
            g = {
                "n_affected": n_aff,
                "changed_predictions": int((new_pred != old_pred).sum()),
                "acc_before": float(accuracy_score(yy, old_pred)),
                "acc_after": float(accuracy_score(yy, new_pred)),
                "fixed": int(((old_pred != yy) & (new_pred == yy)).sum()),
                "broken": int(((old_pred == yy) & (new_pred != yy)).sum()),
                "per_class": {},
                "prediction_transition": {},
            }
            for c in sorted(np.unique(yy)):
                mask = yy == c
                g["per_class"][CLASS_NAMES[int(c)]] = {
                    "support": int(mask.sum()),
                    "acc_before": float(accuracy_score(yy[mask],
                                                       old_pred[mask])),
                    "acc_after": float(accuracy_score(yy[mask],
                                                      new_pred[mask])),
                    "changed": int((new_pred[mask] != old_pred[mask]).sum()),
                    "fixed": int(((old_pred[mask] != yy[mask]) &
                                  (new_pred[mask] == yy[mask])).sum()),
                    "broken": int(((old_pred[mask] == yy[mask]) &
                                   (new_pred[mask] != yy[mask])).sum()),
                }
            for c in sorted(np.unique(yy)):
                mask = yy == c
                if mask.sum():
                    g["prediction_transition"][CLASS_NAMES[int(c)]] = {
                        f"{CLASS_NAMES[int(a)]}->{CLASS_NAMES[int(b)]}": int(n)
                        for (a, b), n in
                        pd.Series(list(zip(old_pred[mask], new_pred[mask])))
                        .value_counts().items() if a != b
                    }
            if gname == "negation":
                # marker frequency in the probe and in affected probe items
                g["marker_frequency_probe"] = {
                    m: int(sum(m in matched_markers(txt_te[i], [m])
                               for i in idx)) for m in NEGATION_MARKERS}
                g["marker_frequency_affected"] = {
                    m: int(sum(m in matched_markers(txt_te[i], [m])
                               for i in aff_pos)) for m in NEGATION_MARKERS}
                # examples per true class and outcome
                examples = {}
                for c in sorted(np.unique(yy)):
                    mask = yy == c
                    cats = {
                        "correct_to_wrong": mask & (old_pred == yy) &
                        (new_pred != yy) & (new_pred != old_pred),
                        "wrong_to_correct": mask & (old_pred != yy) &
                        (new_pred == yy),
                        "changed_still_wrong": mask & (old_pred != yy) &
                        (new_pred != yy) & (new_pred != old_pred),
                        "correct_unchanged": mask & (old_pred == yy) &
                        (new_pred == yy) & (new_pred == old_pred),
                        "wrong_unchanged": mask & (old_pred != yy) &
                        (new_pred == yy) & (new_pred == old_pred),
                    }
                    cname = CLASS_NAMES[int(c)]
                    examples[cname] = {}
                    for cat, m in cats.items():
                        pos = np.where(m)[0]
                        cands = [{
                            "text": txt_te[aff_pos[k]],
                            "deleted_text": edited[k],
                            "y_true": cname,
                            "pred_before": CLASS_NAMES[int(old_pred[k])],
                            "pred_after": CLASS_NAMES[int(new_pred[k])],
                            "conf_before": round(float(conf_before[k]), 3),
                            "conf_after": round(float(conf_after[k]), 3),
                            "markers": matched_markers(txt_te[aff_pos[k]], toks),
                        } for k in pos]
                        examples[cname][cat] = pick_example(cands)
                g["examples"] = examples

            # full-test per-class accuracy for negation-bearing vs other texts
            if gname == "negation":
                has_neg = np.array([
                    bool(matched_markers(t, NEGATION_MARKERS)) for t in txt_te])
                full = {"n_negated": int(has_neg.sum()),
                        "n_other": int((~has_neg).sum()),
                        "acc_negated": float(accuracy_score(
                            y_te[has_neg], base_pred[has_neg])),
                        "acc_other": float(accuracy_score(
                            y_te[~has_neg], base_pred[~has_neg])),
                        "per_class": {}}
                for c in sorted(np.unique(y_te)):
                    for tag, mask0 in (("negated", has_neg), ("other", ~has_neg)):
                        mask = mask0 & (y_te == c)
                        full["per_class"].setdefault(CLASS_NAMES[int(c)], {})[tag] = {
                            "n": int(mask.sum()),
                            "acc": float(accuracy_score(y_te[mask],
                                                        base_pred[mask]))
                            if mask.sum() else None,
                        }
                g["full_test_by_group"] = full
            dom_out["occlusion"][gname] = g
        out[domain] = dom_out
        print(domain, {k: (v.get("n_affected"), round(v.get("acc_before", 0), 4),
                           round(v.get("acc_after", 0), 4))
                       for k, v in dom_out["occlusion"].items()}, flush=True)

    (RESULTS / "interpretation_extended.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote interpretation_extended.json")


if __name__ == "__main__":
    main()

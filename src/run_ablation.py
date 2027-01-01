"""Preprocessing ablations (A1/A2 of the paper).

Re-normalises the raw corpora with different preprocessing flags and re-runs
the in-domain cross-validation for two compact models (word / char TF-IDF +
LinearSVC).  Splits, models and metrics are held constant, so the only thing
that changes between rows is the preprocessing configuration.

Results are flushed to disk after every configuration, so an interrupted run
does not lose completed work:

    python run_ablation.py --grid small --domains digikala snappfood --folds 5 --seeds 1
    python run_ablation.py --grid small --aggregate        # (re)build summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from load_datasets import load_raw
from preprocess_common import PersianPreprocessor, PreprocessConfig

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

RUNS = RESULTS / "ablation_runs.csv"
SUMMARY = RESULTS / "ablation_summary.csv"

GRIDS = {
    "small": {
        "full (default)": {},
        "no-hazm-normaliser": {"hazm_normalizer": False},
        "no-arabic-chars": {"arabic_chars": False},
        "no-diacritics": {"diacritics": False},
        "no-digits": {"digits": False},
        "with-stopwords": {"stopwords": True},
        "keep-emoji": {"emoji_keep": True},
        "no-repeat-collapse": {"collapse_repeats": False},
        "no-url-tagging": {"urls": False, "mentions": False},
        "no-urls": {"urls": False},
        "no-mentions": {"mentions": False},
    },
}


def build_features(texts_tr, texts_te, kind: str):
    if kind == "word":
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                              max_features=200_000, sublinear_tf=True,
                              token_pattern=r"(?u)\b\w+\b")
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                              max_features=400_000, sublinear_tf=True)
    return vec.fit_transform(texts_tr), vec.transform(texts_te)


def aggregate() -> None:
    if not RUNS.exists():
        print("no runs file yet")
        return
    res = pd.read_csv(RUNS)
    res = res.drop_duplicates(subset=["config", "domain", "features", "seed", "fold"])
    summ = (res.groupby(["config", "domain", "features"], sort=False)
               .agg(n_eval=("accuracy", "size"),
                    accuracy=("accuracy", "mean"), acc_std=("accuracy", "std"),
                    macro_f1=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                    mcc=("mcc", "mean"))
               .round(4).reset_index())
    res.to_csv(RUNS, index=False)
    summ.to_csv(SUMMARY, index=False)
    print(f"{len(res)} runs -> {len(summ)} summary rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="small", choices=list(GRIDS))
    ap.add_argument("--domains", nargs="*",
                    default=["digikala", "snappfood", "deepsentipers"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    if args.aggregate:
        aggregate()
        return

    done: set[tuple[str, str]] = set()
    if RUNS.exists():
        prev = pd.read_csv(RUNS)
        prev = prev.drop_duplicates(subset=["config", "domain", "features", "seed", "fold"])
        need = args.folds * args.seeds * 2
        counts = prev.groupby(["config", "domain"]).size()
        done = {k for k, n in counts.items() if n >= need}
        print(f"resume: {len(done)} (config, domain) units already complete", flush=True)

    raw = load_raw()
    raw = raw[raw.domain.isin(args.domains)].reset_index(drop=True)
    print(f"loaded {len(raw)} raw rows for {args.domains}", flush=True)

    for cfg_name, overrides in GRIDS[args.grid].items():
        if all((cfg_name, d) in done for d in args.domains):
            print(f"[{cfg_name}] all domains already complete; skipped", flush=True)
            continue
        cfg = PreprocessConfig(**overrides)
        pre = PersianPreprocessor(cfg)
        df = raw.copy()
        df["text"] = [pre.clean(t) for t in df["text"]]
        df = df[df["text"].str.strip().str.len() > 0]

        for domain in args.domains:
            if (cfg_name, domain) in done:
                print(f"[{cfg_name}][{domain}] skipped (already complete)", flush=True)
                continue
            sub = (df[df.domain == domain]
                     .drop_duplicates(subset=["text"])
                     .reset_index(drop=True))
            y = sub["label"].to_numpy()
            lab_present = np.unique(y)
            rows = []
            for seed in range(args.seeds):
                skf = StratifiedKFold(args.folds, shuffle=True, random_state=seed)
                for fold, (tr, te) in enumerate(skf.split(sub["text"], y)):
                    for kind in ("word", "char"):
                        Xtr, Xte = build_features(sub["text"].iloc[tr],
                                                  sub["text"].iloc[te], kind)
                        clf = LinearSVC(C=1.0).fit(Xtr, y[tr])
                        p = clf.predict(Xte)
                        rows.append({
                            "config": cfg_name, "domain": domain, "seed": seed,
                            "fold": fold, "features": kind,
                            "n_train": len(tr), "n_test": len(te),
                            "accuracy": accuracy_score(y[te], p),
                            "macro_f1": f1_score(y[te], p, average="macro",
                                                 labels=lab_present, zero_division=0),
                            "mcc": matthews_corrcoef(y[te], p),
                        })
            # flush after each domain so partial progress is never lost
            part = pd.DataFrame(rows)
            header = not RUNS.exists()
            part.to_csv(RUNS, mode="a", header=header, index=False,
                        encoding="utf-8")
            print(f"[{cfg_name}][{domain}] {len(part)} runs written", flush=True)

        del df

    (RESULTS / "ablation_meta.json").write_text(json.dumps({
        "grid": args.grid, "domains": args.domains,
        "folds": args.folds, "seeds": args.seeds,
        "configs": {k: PreprocessConfig(**v).as_dict()
                    for k, v in GRIDS[args.grid].items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    aggregate()


if __name__ == "__main__":
    main()

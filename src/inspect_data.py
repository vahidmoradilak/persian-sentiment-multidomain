"""Initial audit of the three Persian sentiment sources.

Prints shape, columns, label distribution, duplicate/near-duplicate counts and
text length statistics. Output is saved to results/data_audit.json.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

report = {}


def stats(name, df, text_col, label_col):
    n = len(df)
    dup = df.duplicated(subset=[text_col]).sum()
    empty = df[text_col].fillna("").astype(str).str.strip().eq("").sum()
    lens = df[text_col].fillna("").astype(str).str.len()
    report[name] = {
        "n_rows": int(n),
        "columns": list(df.columns),
        "label_counts": {
            str(k): int(v) for k, v in df[label_col].value_counts().items()
        },
        "duplicate_texts": int(dup),
        "empty_texts": int(empty),
        "text_len": {
            "min": int(lens.min()),
            "median": float(lens.median()),
            "mean": round(float(lens.mean()), 1),
            "max": int(lens.max()),
        },
    }


# ---------------- Digikala (ODMP export) ----------------
dk = pd.read_csv(RAW / "digikala_odmp.csv")
dk = dk[dk["comment"].notna() & dk["label"].notna()]
stats("digikala", dk, "comment", "label")
report["digikala"]["recommend_counts"] = {
    str(k): int(v) for k, v in dk["recommend"].value_counts().items()
}

# ---------------- SnappFood ----------------
sf = pd.read_csv(RAW / "snappfood_raw.csv")
sf = sf.dropna(subset=["comment"])
stats("snappfood", sf, "comment", "label")

# ---------------- DeepSentiPers ----------------
ds = pd.read_csv(RAW / "deepsentipers_original.csv")
ds.columns = ["comment", "label"]
ds = ds.dropna(subset=["comment"])
stats("deepsentipers", ds, "comment", "label")

for k, v in report.items():
    print("=" * 60)
    print(k)
    print(json.dumps(v, ensure_ascii=False, indent=2))

(RESULTS / "data_audit.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("\nsaved ->", RESULTS / "data_audit.json")

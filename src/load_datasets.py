"""Raw loading of the three Persian corpora (no normalisation applied).

Shared by `build_unified_dataset.py` and `run_ablation.py` so that the
preprocessing ablation can normalise from scratch with different flags.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"


def load_raw() -> pd.DataFrame:
    """Columns: domain, label (0/1/2), label5 (fine grade), text, split_group."""
    # --- Digikala (Excel export, converted to CSV during setup) -----------------
    dk = pd.read_csv(RAW / "digikala_odmp.csv")
    dk = dk[dk["comment"].notna() & dk["label"].notna()].copy()
    dk["label"] = dk["label"].astype(int)
    dk["domain"] = "digikala"
    dk["text"] = dk["comment"].astype(str)
    dk["label5"] = dk["label"]
    dk["split_group"] = "u" + dk.groupby("user_id").ngroup().astype(str)

    # --- SnappFood ------------------------------------------------------------
    sf = pd.read_csv(RAW / "snappfood_raw.csv")
    sf = sf[sf["comment"].notna()].copy()
    sf["domain"] = "snappfood"
    sf["label"] = sf["label"].map({"SAD": 0, "HAPPY": 2})
    sf["text"] = sf["comment"].astype(str)
    sf["label5"] = sf["label"]
    sf["split_group"] = "x" + pd.Series(np.arange(len(sf))).astype(str)

    # --- DeepSentiPers --------------------------------------------------------
    ds = pd.read_csv(RAW / "deepsentipers_original.csv")
    ds.columns = ["text", "label"]
    ds = ds[ds["text"].notna()].copy()
    ds["domain"] = "deepsentipers"
    ds["label5"] = ds["label"].astype(int)
    ds["label"] = ds["label"].astype(int).map({-2: 0, -1: 0, 0: 1, 1: 2, 2: 2})
    ds["split_group"] = "x" + pd.Series(np.arange(len(ds))).astype(str)

    cols = ["domain", "label", "label5", "text", "split_group"]
    return pd.concat([dk[cols], sf[cols], ds[cols]], ignore_index=True)

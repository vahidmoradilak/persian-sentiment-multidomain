# Persian Sentiment Analysis across Heterogeneous Domains

[![DOI](https://zenodo.org/badge/github/1520461457.svg)](https://doi.org/10.5281/zenodo.25872421)

**Label-space harmonisation and multi-domain evaluation in Persian sentiment analysis: an empirical framework with leakage control, cross-domain transfer and a few-shot curve**

[Vahid Moradi](mailto:moradilak@ihu.ac.ir) · [Mohammad Ali Javadzadeh](mailto:javadzade@ihu.ac.ir) · [Ali Zhaleh Karimi](mailto:azhkarimi@ihu.ac.ir)  
Imam Hossein University, Tehran, Iran

This repository is the reproducibility package for a multi-domain Persian sentiment
benchmark. It harmonises three public corpora with different label schemes
(binary SnappFood, 3-way Digikala, 5-way DeepSentiPers) into one 3-class label space
and evaluates classical sparse models, learned-representation baselines and a
CPU-fine-tuned Persian transformer under a leakage-audited protocol:
in-domain cross-validation, leave-one-domain-out (LODO) transfer, few-shot target
adaptation, preprocessing ablations, paired statistical tests and occlusion-based
interpretability.

- Manuscript title (Persian): یکنواخت‌سازی فضای برچسب و ارزیابی چنددامنه‌ای در تحلیل احساسات فارسی: چارچوبی تجربی با کنترل نشت داده، انتقال بین‌دامنه و منحنی کم‌نمونه
- All experiments are CPU-only.
- The repository contains **no raw corpus text**; see [Data](#data) and [DATA.md](DATA.md).

## Repository layout

```
.
├─ README.md                 this file
├─ DATA.md                   corpus sources, checksums, licence note, reconstruction
├─ LICENSE                   MIT (code only)
├─ CITATION.cff              how to cite
├─ requirements.txt          pinned Python environment (tested on Python 3.13)
├─ .gitignore / .gitattributes
├─ data_raw/                 created by src/download_data.py (git-ignored)
├─ data_processed/           near_duplicates.csv (committed); unified.csv (built locally, git-ignored)
├─ notebooks/
│  └─ fine_tune_colab.ipynb  optional GPU branch (ParsBERT/mBERT); NOT the reported results
├─ results/                  all committed numbers: CSV/JSON/Markdown tables + figures/
└─ src/
   ├─ download_data.py       fetch + SHA-256 verify + convert the three corpora
   ├─ preprocess_common.py   Persian normalisation (flag-driven)
   ├─ load_datasets.py       raw loaders shared by the pipeline
   ├─ build_unified_dataset.py  unified corpus + MinHash/LSH near-duplicate audit
   ├─ leak_audit.py          Jaccard verification of near-duplicate candidates
   ├─ inspect_data.py        initial audit -> results/data_audit.json
   ├─ run_baselines.py       in-domain baselines (5 folds × 3 seeds)
   ├─ run_lodo.py            LODO zero-shot + few-shot curve (5 repeats)
   ├─ run_embed_baselines.py fastText mean / IDF baselines
   ├─ run_transformer_cpu.py ALBERT-fa CPU fine-tuning (the reported transformer)
   ├─ paired_transformer_surface.py, albert_truncation.py
   ├─ run_ablation.py        preprocessing ablation (9 configs)
   ├─ ablation_paired_tests.py, run_extra_ablations.py
   ├─ preprocess_validation_selection.py, baselines_drop_neardup.py
   ├─ controlled_transfer.py, domain_distance_adaptive.py, label_space_and_fewshot.py
   ├─ stats_tests.py, bootstrap_ci.py, hierarchical_bootstrap.py, significance_extended.py
   ├─ interpret.py, interpret_extended.py
   ├─ make_figures_fa.py, make_figures.py, make_paper_tables.py
```

## Data

| Domain | Source | Raw rows | Unified rows | Label scheme |
|---|---|---:|---:|---|
| Digikala (e-commerce) | [Arminkhayati/Digikala-comments-sentiment-analysis](https://github.com/Arminkhayati/Digikala-comments-sentiment-analysis) | 65,371 | 65,368 | 3-way (neg / neu / pos) |
| SnappFood (food delivery) | [parvvaresh/SnappFood](https://github.com/parvvaresh/SnappFood) | 70,000 | 69,999 | binary (neg / pos, no neutral) |
| DeepSentiPers (digital opinions) | [JoyeBright/DeepSentiPers](https://github.com/JoyeBright/DeepSentiPers) | 5,560 | 5,560 | 5-way → mapped to 3-way |
| **Total** | | **140,931** | **140,927** | |

Unified label space: `{0: negative, 1: neutral, 2: positive}`; DeepSentiPers
`-2, -1 → 0`, `0 → 1`, `1, 2 → 2`. The 77 exact cross-domain duplicates are removed
only for the transfer experiments, so the in-domain denominators differ slightly
(SnappFood 69,891 vs 69,937; DeepSentiPers 5,292 vs 5,323; Digikala 62,905); this is
documented in the manuscript.

**The raw corpora are not redistributed here** because none of the upstream
repositories declares a license. Download them with:

```bash
python src/download_data.py
```

The script downloads the three original files, verifies their SHA-256 checksums,
and converts the Digikala Excel file to `data_raw/digikala_odmp.csv`. Details,
citations and the expected checksum of the rebuilt `unified.csv` are in
[DATA.md](DATA.md).

## Headline results

All values are from the committed outputs in `results/` (see `results/paper_tables.md`
and `results/paper_numbers.json`). Macro-F1 is macro-averaged over the classes present
in each dataset (the scikit-learn default); SnappFood has no neutral class, so its
in-domain macro-F1 averages the two present classes. In the frozen
`results/paper_tables.md`, the SnappFood LODO/few-shot macro-F1 is additionally
reported in the unified 3-class space (absent neutral class = 0, i.e. 2/3 of the
present-class value: `results/lodo_summary.csv` gives 0.762, the frozen table says
0.508). See the note on `make_paper_tables.py` below.

| Setting | SnappFood | Digikala | DeepSentiPers |
|---|---:|---:|---:|
| In-domain best macro-F1 (5 folds × 3 seeds) | 0.860 (LogReg-char+word) | 0.617 (LogReg-char+word) | 0.620 (SVC-char+word) |
| Zero-shot LODO best macro-F1 | 0.508 (SVC-word) | 0.546 (SVC-word) | 0.365 (SVC-char+word) |
| Zero-shot LODO accuracy | 0.742 | 0.741 | 0.470 |
| ALBERT-fa CPU macro-F1 (max 6k train / 3k test) | 0.854 | 0.574 | 0.673 |

Key findings:

- Domain shift is strongly asymmetric; the neutral class is the hardest everywhere
  (F1 ≈ 0.16–0.37).
- Few-shot gains are small at k = 5 and 25; paired bootstrap 95% CIs exclude zero at
  k = 100 and k = 500. Wilcoxon over 5 repeats can never reach p < 0.05 (minimum
  two-sided p = 0.0625), so the paired bootstrap is the primary evidence.
- In two of three target domains a single compatible source beats pooling both
  sources (evidence of negative transfer).
- Preprocessing ablations move macro-F1 by less than ~0.01 in most cases; the Hazm
  normaliser matters mainly for DeepSentiPers character n-grams, and stop-word
  removal hurts Digikala.
- 309 significance tests were run (186 significant); the full extended table is
  `results/significance_tests_extended.csv`.

## Setup

Tested with **Python 3.13.0** on CPU-only Windows. From the repository root:

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# Linux / macOS:  source .venv/bin/activate
pip install -r requirements.txt
# Optional on Linux (CPU-only PyTorch wheel):
# pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

On Windows set `PYTHONIOENCODING=utf-8` (or `set PYTHONUTF8=1`) so Persian text prints
correctly:

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

Download the data (see [DATA.md](DATA.md)):

```bash
python src/download_data.py
```

## Reproducing the results

Run from the repository root in this order. Heavy scripts (`run_baselines.py`,
`run_lodo.py`, `run_ablation.py`, `run_transformer_cpu.py`) append to their output
files and skip completed units, so an interrupted run can simply be restarted.
The reported ALBERT-fa CPU fine-tuning took about 2 hours on the machine used for the
paper.

```bash
# 0) data audit and unified corpus
python src/inspect_data.py
python src/build_unified_dataset.py

# 1) in-domain baselines (5 folds x 3 seeds) -> results/baselines_*.csv
python src/run_baselines.py --folds 5 --seeds 3

# 2) leave-one-domain-out + few-shot curve -> results/lodo_*.csv
python src/run_lodo.py --shots 0 5 25 100 500 --repeats 5

# 3) fastText mean / IDF baselines -> results/baselines_embed.csv
python src/run_embed_baselines.py --folds 5 --seeds 3

# 4) ALBERT-fa on CPU (reported transformer, ~2 h) -> results/transformer_results.csv
python src/run_transformer_cpu.py --domains deepsentipers snappfood digikala \
    --model m3hrdadfi/albert-fa-base-v2 --max-train 6000 --max-test 3000 \
    --max-len 48 --epochs 2
python src/paired_transformer_surface.py
python src/albert_truncation.py

# 5) preprocessing ablation (9 configs x 3 domains) and companions
python src/run_ablation.py --grid small --folds 5 --seeds 1
python src/ablation_paired_tests.py
python src/run_extra_ablations.py
python src/preprocess_validation_selection.py
python src/baselines_drop_neardup.py

# 6) controlled transfer, domain distance, label-space / few-shot controls
python src/controlled_transfer.py
python src/domain_distance_adaptive.py
python src/label_space_and_fewshot.py

# 7) statistical tests (needs steps 1, 2 and 5)
python src/stats_tests.py
python src/bootstrap_ci.py
python src/hierarchical_bootstrap.py
python src/significance_extended.py

# 8) interpretability (occlusion) - run once per domain (accumulates in interpretation_all.json)
python src/interpret.py --domain deepsentipers
python src/interpret.py --domain snappfood
python src/interpret.py --domain digikala
python src/interpret_extended.py

# 9) figures (Persian digits; committed figures come from this script)
python src/make_figures_fa.py

# 10) article tables and machine-readable numbers
python src/make_paper_tables.py
```

Notes:

- `src/make_figures.py` is an English-label variant that writes the **same filenames**
  in `results/figures/`; the committed figures are generated by
  `src/make_figures_fa.py`. Do not run `make_figures.py` unless you want to replace
  them.
- `src/leak_audit.py`, `src/load_datasets.py` and `src/preprocess_common.py` are
  helper modules imported by the scripts above; they are not run directly.
- `notebooks/fine_tune_colab.ipynb` is an optional GPU branch (ParsBERT/mBERT) and is
  **not** the source of any reported number. The reported transformer results are
  produced by `src/run_transformer_cpu.py`.
- **`src/make_paper_tables.py` vs the committed `results/paper_tables.md` /
  `results/paper_numbers.json`:** the two files in `results/` are the frozen
  article-review snapshot and are **not** regenerated byte-for-byte by the script.
  Running the script overwrites them with values derived directly from the committed
  `results/*.csv` files; the differences are:
  1. SnappFood LODO/few-shot macro-F1 (and its std): the frozen table uses the
     unified 3-class convention (neutral F1 = 0, i.e. 2/3 of the present-class
     value), whereas the script copies `macro_f1` from `lodo_summary.csv`
     (present-class convention; e.g. 0.762 vs 0.508 at 0-shot).
  2. A few last-decimal cells (0.001-0.002 in accuracy / macro-F1 / MCC) in the
     zero-shot LODO, few-shot and single-source transfer tables, because the frozen
     tables were assembled from a slightly later rerun of those experiments than
     the committed summary CSVs.
  3. Table 5: the frozen version lists 9 preprocessing configs, while
     `ablation_summary.csv` also contains `no-urls` and `no-mentions` (11 rows).
  The committed `results/` numbers were intentionally left untouched. Copy the two
  files aside before running the script if you want to keep the frozen versions.

## Leakage-control protocol

1. Remove exact duplicate texts within the unified corpus.
2. Verify near-duplicates with Jaccard ≥ 0.8 on 5-character shingles (LSH proposes
   candidates; the Jaccard check confirms them).
3. Drop verified near-duplicate pairs across source/target boundaries in the
   transfer experiments.
4. Fit every step (including vectorizers) on the training part of each fold only.
5. No hyper-parameter tuning on test data; validation data are carved out of the
   training part.
6. Preprocessing defaults are treated as a configurable choice and reported as an
   ablation study rather than assumed.

## Limitations and disclosures

- ParsBERT, XLM-R, mBERT and mDeBERTa were **not** run on CPU; only ALBERT-fa was
  fine-tuned, with a CPU cap of ~6,000 training and 3,000 test items, `max_len=48`
  and 2 epochs. The Colab notebook is an optional extension and is not used for any
  reported result.
- No fourth social-media corpus and no human annotation of irony/ambiguity were
  added.
- Causal attribution of negation, contrast or irony is not possible; the
  interpretation analyses are descriptive.
- `LogReg-char+word` was not run in LODO/few-shot; only the four reported model
  levels appear there.
- Adaptive JSD source weighting is exploratory/post-hoc and does not establish
  causality or a transfer ranking.
- Pairwise confidence intervals for all 309 McNemar tests were not precomputed; the
  full table is in `results/significance_tests_extended.csv`.
- Near-duplicate grouping with union-find, and memory/inference-time measurements,
  were not performed.
- Numbers may differ in the last decimal place on a different hardware/library
  stack; the committed outputs were produced with the pinned environment in
  `requirements.txt`.

## Citation

If you use this code or benchmark, please cite it using the metadata in
[CITATION.cff](CITATION.cff). If you use the corpora, please also cite their
original papers/repositories listed in [DATA.md](DATA.md).

## License and data availability

- **Code:** MIT License, see [LICENSE](LICENSE).
- **Data:** not redistributed here; see [DATA.md](DATA.md) for the original sources,
  checksums and licensing status.
- **Results:** the numeric outputs in `results/` and `data_processed/near_duplicates.csv`
  are released with the repository. Prediction files contain only indices, labels and
  predicted labels, no text.

## Contact

Corresponding author: **Vahid Moradi** — `moradilak@ihu.ac.ir`  
Repository: <https://github.com/vahidmoradilak/persian-sentiment-multidomain>

---

## خلاصهٔ فارسی

این مخزن، بستهٔ بازتولیدپذیری مقالهٔ «یکنواخت‌سازی فضای برچسب و ارزیابی چنددامنه‌ای در
تحلیل احساسات فارسی: چارچوبی تجربی با کنترل نشت داده، انتقال بین‌دامنه و منحنی کم‌نمونه»
است. سه پیکرهٔ عمومی (دیجی‌کالا، اسنپ‌فود و DeepSentiPers) با طرح‌های برچسب ناهمگون
(سه‌کلاسه، دوکلاسه و پنج‌کلاسه) به فضای مشترک سه‌کلاسه نگاشت می‌شوند و خطوط پایهٔ
درون‌دامنه‌ای، انتقال بین‌دامنه (LODO)، منحنی کم‌نمونه، مطالعات حذف پیش‌پردازش،
آزمون‌های آماری و تحلیل تفسیرپذیری با پروتکل کنترل نشت داده ارزیابی می‌شوند. همهٔ
آزمایش‌ها روی CPU اجرا شده‌اند.

- **داده‌ها:** متن خام پیکره‌ها به‌دلیل نبود مجوز صریح در مخازن اصلی در این مخزن قرار
  داده نشده است؛ با اجرای `python src/download_data.py` از منابع اصلی دانلود،
  راستی‌آزمایی (SHA-256) و آماده می‌شوند. جزئیات در `DATA.md`.
- **کد:** با مجوز MIT (فایل `LICENSE`)؛ داده‌ها مشمول این مجوز نیستند.
- **نتایج:** همهٔ خروجی‌های عددی در `results/` و جدول‌های آماده در
  `results/paper_tables.md` موجود است. فایل‌های پیش‌بینی فقط شامل شاخص، برچسب و
  پیش‌بینی‌اند و متنی ندارند.
- **توجه دربارهٔ جدول‌های مقاله:** `results/paper_tables.md` و
  `results/paper_numbers.json` نسخهٔ تثبیت‌شدهٔ مقاله‌اند و اجرای مجدد
  `src/make_paper_tables.py` آن‌ها را با تفاوت‌های جزئی بازنویسی می‌کند (قرارداد
  سه‌کلاسه برای LODO/کم‌نمونهٔ اسنپ‌فود، چند رقم آخر در چند سلول، و دو پیکربندی
  بیشتر در جدول ۵). جزئیات در بخش Notes آمده است.
- **محدودیت‌ها:** ParsBERT/XLM-R/mBERT/mDeBERTa روی CPU اجرا نشدند و فقط ALBERT-fa
  با سقف ۶٬۰۰۰ نمونهٔ آموزشی و ۳٬۰۰۰ نمونهٔ آزمون اجرا شده است؛ پیکرهٔ چهارم و
  حاشیه‌نویسی انسانی کنایه/ابهام انجام نشده؛ تحلیل‌های تفسیرپذیری توصیفی‌اند.
- **نویسندهٔ مسئول:** وحید مرادی — `moradilak@ihu.ac.ir`

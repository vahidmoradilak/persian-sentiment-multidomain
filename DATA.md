# Data sources and reconstruction

This benchmark uses three public Persian sentiment corpora. **The raw texts and the
full-text `data_processed/unified.csv` are not redistributed in this repository**:
none of the three upstream repositories declares a license, so redistribution of the
raw comments is left to the original sources. The repository releases the pipeline,
the derived index-level artefacts (`data_processed/near_duplicates.csv`), and all
numeric results. `src/download_data.py` fetches the original files and verifies them.

## 1. Upstream sources

| Domain | Upstream repository | File | Size (bytes) | SHA-256 (upstream) | Labels |
|---|---|---|---:|---|---|
| Digikala (e-commerce) | [Arminkhayati/Digikala-comments-sentiment-analysis](https://github.com/Arminkhayati/Digikala-comments-sentiment-analysis) | `data.xls` | 61,496,832 | `a02ca630d6368c2b383571dc69bc043ede3918201f75e5df08f29eb478a2e92c` | 0 / 1 / 2 = negative / neutral / positive |
| SnappFood (food delivery) | [parvvaresh/SnappFood](https://github.com/parvvaresh/SnappFood) | `data/Snappfood.csv` | 11,975,742 | `f595b5af808a195f8b53b196066b56e07716ba679fb6603865edd30ca40ae88b` | `SAD` → 0, `HAPPY` → 2 (no neutral) |
| DeepSentiPers (digital opinions) | [JoyeBright/DeepSentiPers](https://github.com/JoyeBright/DeepSentiPers) | `Dataset/original.csv` | 1,080,752 | `d67a3bacb40cba031056d2a59e6c20643e1e38c07d70886464e609e3137b8d8f` | −2, −1 → 0; 0 → 1; 1, 2 → 2 |

Exact download URLs are listed in `src/download_data.py`.

The local `data_raw/digikala_odmp.xls` used for the reported results differs from the
current upstream `data.xls` in only 18 metadata bytes (file timestamps); the cell
contents are identical. `src/download_data.py` therefore verifies the upstream
SHA-256 and converts the file to `data_raw/digikala_odmp.csv` (UTF-8 with BOM,
CRLF line endings, thousands separators preserved in `id`, `product_id`, `user_id`).
The conversion keeps the `user_id` formatting because `split_group` is derived from
the string `user_id`; with this layout `build_unified_dataset.py` reproduces the
released `unified.csv` **byte-for-byte**:

```
SHA-256(data_processed/unified.csv) = 9acdebfe7c6d084fe5ee0e586c4423ffcf67e2e7046b68f6cdd2e890e9f67718
```

Expected conversion checks: 65,535 rows; columns `id, product_id, product_title,
title_en, user_id, likes, dislikes, verification_status, recommend, title, comment,
label, advantages, disadvantages`.

### Citations

- **DeepSentiPers** — J. PourMostafa Roshan Sharami, P. Abbasi Sarabestani,
  S. A. Mirroshandel, *DeepSentiPers: Novel Deep Learning Models Trained Over
  Proposed Augmented Persian Sentiment Corpus*, arXiv:2004.05328, 2020.
  Its sentences are drawn from the SentiPers corpus (arXiv:1801.07737).
- **SnappFood** — dataset distributed in the `parvvaresh/SnappFood` repository
  (see its README for details).
- **Digikala comments** — dataset distributed in
  `Arminkhayati/Digikala-comments-sentiment-analysis` (annotated at Persian Gulf
  University, per its README).

## 2. Reconstruction

```bash
python src/download_data.py          # fetch + verify + convert (~75 MB download)
python src/inspect_data.py           # results/data_audit.json
python src/build_unified_dataset.py  # data_processed/unified.csv + near_duplicates.csv + results/unified_stats.json
```

`src/download_data.py` requires `xlrd` (`pip install -r requirements.txt` includes it).
The raw files are written to `data_raw/`, which is git-ignored. A copy of the
`unified.csv` rebuilt from the upstream files matches the released hash above; the
`unified_stats.json` numbers are identical to the committed file (the committed JSON
predates an extra `hazm_normaliser` key in the config block, all counts match).

## 3. Unified corpus schema (`data_processed/unified.csv`)

| Column | Meaning |
|---|---|
| `domain` | `digikala`, `snappfood`, `deepsentipers` |
| `label` | unified 3-way label: 0 = negative, 1 = neutral, 2 = positive |
| `label5` | original fine-grained grade (5-way for DeepSentiPers, else same as `label`) |
| `text` | normalised text (`src/preprocess_common.py`, default config) |
| `split_group` | group key used by the group-aware splits (`u<k>` from `user_id` for Digikala, `x<row>` otherwise) |

| Domain | Raw rows (audit) | Unified rows | Labels (unified) | Text-unique / after cross-domain dedup |
|---|---:|---:|---|---|
| SnappFood | 70,000 | 69,999 | neg 34,983 / pos 34,954 | 69,937 / 69,891 |
| Digikala | 65,371 | 65,368 | neg 17,610 / neu 6,266 / pos 39,029 | 62,905 / 62,905 |
| DeepSentiPers | 5,560 | 5,560 | neg 533 / neu 2,266 / pos 2,524 | 5,323 / 5,292 |
| **Total** | **140,931** | **140,927** | | **138,165 / 138,088** |

The unified corpus has 2,839 exact duplicate rows and 139 hashes with conflicting
labels; the min-hash LSH pre-pass generates 71,290 candidate near-duplicate pairs,
which are verified with Jaccard ≥ 0.8 on 5-character shingles (see
`data_processed/near_duplicates.csv`, indices into `unified.csv`). The 77 exact
cross-domain duplicates are removed only for the transfer experiments; the
in-domain experiments use the text-unique sets (Table 1 of the manuscript).

## 4. Privacy check

A scan of the normalised `unified.csv` texts found **no** email addresses, mobile or
landline phone numbers, or URLs (0 matches). The raw Digikala file contains a
pseudonymous numeric `user_id` (kept only for grouping) and product metadata; the
released pipeline never publishes raw rows.

## 5. Licensing and attribution

- The upstream repositories above do not include a `LICENSE` file. Before
  redistributing any of the raw comments, obtain permission from the original
  authors or use the upstream repositories directly.
- The code in this repository is released under the MIT License (see `LICENSE`).
  That license does not extend to the third-party corpora.
- If you use the corpora, cite the original papers/repositories listed above.
- If an upstream author requests removal, only the local copies are affected;
  nothing from the corpora is stored in this repository.

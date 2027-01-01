# Summary of experiment results (draft text for the article)

> این فایل خلاصهٔ نتایج نهایی است و با `results/paper_tables.md` هم‌خوان نگه داشته می‌شود.
> همهٔ اعداد از تقسیم‌های مشترک و پروتکل ایمن از نشت داده به دست آمده‌اند.

## Corpus

| Domain | N | Label counts |
|---|---|---|
| SnappFood | 70,000 | SAD: 35,000 / HAPPY: 35,000 |
| Digikala | 65,371 | negative: 18,072 / neutral: 6,352 / positive: 40,947 |
| DeepSentiPers | 5,560 | furious/angry → negative; neutral; happy/delighted → positive |

Duplicate audit: 2,279 exact duplicates inside Digikala; 202 inside DeepSentiPers;
near-duplicate pairs (verified with Jaccard ≥ 0.8) removed across source/target
boundaries of the transfer experiments.

## In-domain (5-fold × 3 seeds; mean ± std)

| Domain | Best model | Macro-F1 | Accuracy |
|---|---|---|---|
| SnappFood | LogReg-char+word | 0.860 ± 0.004 | 0.860 |
| Digikala | LogReg-char+word | 0.617 ± 0.005 | 0.791 |
| DeepSentiPers | SVC-char+word | 0.620 ± 0.015 | 0.718 |

Learned-representation baselines (fastText mean / IDF): SnappFood 0.838 / 0.834;
Digikala 0.517 / 0.516; DeepSentiPers 0.309 / 0.319. Averaging word vectors drops
word order and negation, so the gap grows with text complexity.

The neutral class is the hardest single class everywhere (F1 ≈ 0.16–0.37).

## Leave-one-domain-out zero-shot

| Target | Best model | Accuracy | Macro-F1 | MCC |
|---|---|---|---|---|
| SnappFood | SVC-word | 0.742 | 0.508 | 0.514 |
| Digikala | SVC-word | 0.741 | 0.546 | 0.479 |
| DeepSentiPers | SVC-char+word | 0.470 | 0.365 | 0.171 |

In-domain → LODO drop (macro-F1): SnappFood −0.352, DeepSentiPers −0.255,
Digikala −0.071. Domain shift is strongly asymmetric.

## Few-shot transfer curve (SVC char+word; per-class k in source+target training)

| Target | k=0 | k=5 | k=25 | k=100 | k=500 |
|---|---|---|---|---|---|
| SnappFood | 0.499 | 0.504 | 0.508 | 0.520 | 0.534 |
| Digikala | 0.545 | 0.545 | 0.549 | 0.556 | 0.571 |
| DeepSentiPers | 0.365 | 0.368 | 0.377 | 0.405 | 0.472 |

From 500 labelled target examples (DeepSentiPers) macro-F1 moves from 0.365 → 0.472;
in-domain macro-F1 is 0.620.

Paired bootstrap (1000 replicates, SVC char+word): the 95% CI excludes zero at
k=100 and k=500 for all three domains (e.g. DeepSentiPers Δ = +0.040 [0.008, 0.068]
at k=100 and +0.106 [0.070, 0.150] at k=500), but not at k=5 or k=25.

## Ablation (preprocessing, 9 configs × 3 domains × 2 features)

- Turning off the Hazm normaliser hurts DeepSentiPers (char 0.617 → 0.611,
  word 0.601 → 0.592) but is < 0.002 on Digikala/SnappFood.
- Arabic-character normalisation matters mostly for DeepSentiPers char (0.617 → 0.611).
- Stop-word removal hurts Digikala (char 0.585 → 0.576, word 0.605 → 0.601) but
  slightly helps DeepSentiPers word (0.601 → 0.606); no general recommendation.
- Diacritics / digits / URL tagging / emoji / repeated-character collapsing:
  < 0.002 everywhere (mostly absent from these corpora).

## Label granularity (DeepSentiPers, same features/folds)

| Task | word | char |
|---|---|---|
| 5-class | 0.472 | 0.477 |
| 3-class | 0.603 | 0.609 |
| 2-class | 0.708 | 0.731 |

## Single-source transfer (macro-F1)

Best single source vs the two-source LODO model: DeepSentiPers 0.424 vs 0.365,
SnappFood 0.768 vs 0.508, Digikala 0.503 vs 0.546. In two of three domains a single
compatible source beats pooling both sources — evidence of negative transfer.

## Fine-tuned Persian transformer (ALBERT-fa, CPU-capped)

Group-aware 80/20 split per domain, ≤6,000 training items, max_len 48, 2 epochs:

| Domain | n_train / n_test | Accuracy | Macro-F1 | MCC |
|---|---|---|---|---|
| DeepSentiPers | 3,832 / 1,065 | 0.724 | 0.673 | 0.547 |
| SnappFood | 5,400 / 3,000 | 0.854 | 0.854 | 0.712 |
| Digikala | 5,400 / 3,000 | 0.712 | 0.574 | 0.486 |

With one tenth of the data the transformer beats the best surface model on the small
domain, ties it on SnappFood and trails it on Digikala; comparison with Table 2 is
approximate, not a paired test.

## Interpretation (occlusion)

- Deleting negation markers changes accuracy by −0.008 (DeepSentiPers), −0.022
  (SnappFood) and −0.050 (Digikala).
- Deleting intensifier tokens: −0.077 / −0.012 / −0.010 respectively.
- Emoji removal changes nothing (no emoji in the evaluated splits).
- Negated texts are systematically harder (Digikala accuracy 0.724 vs 0.842).

## Statistical significance (alpha = 0.05)

309 tests, 186 significant. McNemar within the same test fold: SVC-char+word differs
from SVC-word in 8/9 in-domain and 55/75 LODO comparisons; SVC-char in 4/9 and 55/75.
Wilcoxon on the five few-shot repeats cannot reach p < 0.05 (minimum two-sided
p = 0.0625), so the paired bootstrap is the primary evidence.

## Open items

- Human label validation (inter-annotator agreement) — pending.
- Full-data GPU fine-tuning of ParsBERT/mBERT (Colab notebook provided) — pending.
- Final manuscript preparation and English abstract polish.

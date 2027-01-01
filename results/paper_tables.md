# نتایج قابل استفاده در مقاله


## Table 1. Corpus description (unified corpus and analysis set)

| domain | n (unified rows) | n (analyzed, text-unique) | labels (unified) | median chars | raw duplicate texts (audit) | removed duplicate rows |
|---|---|---|---|---|---|---|
| SnappFood (food delivery) | 69999 | 69937 | neg:34983, pos:34954 | 66 | 0 | 62 |
| Digikala (e-commerce) | 65368 | 62905 | neg:17610, neu:6266, pos:39029 | 82 | 2279 | 2463 |
| DeepSentiPers (digital opinions) | 5560 | 5323 | neg:533, neu:2266, pos:2524 | 88 | 202 | 237 |

## Table 2. In-domain baselines (5-fold x 3 seeds, mean ± std)

| domain | model | accuracy | macro-F1 | MCC |
|---|---|---|---|---|
| SnappFood (food delivery) | LogReg-char+word | 0.860±0.004 | 0.860±0.004 | 0.721 |
| SnappFood (food delivery) | NB-word | 0.855±0.003 | 0.855±0.003 | 0.717 |
| SnappFood (food delivery) | SVC-word | 0.854±0.003 | 0.853±0.003 | 0.708 |
| SnappFood (food delivery) | SVC-char | 0.852±0.004 | 0.851±0.004 | 0.705 |
| SnappFood (food delivery) | SVC-char+word | 0.851±0.003 | 0.851±0.003 | 0.704 |
| SnappFood (food delivery) | FastText-mean | 0.838±0.003 | 0.838±0.003 | 0.680 |
| SnappFood (food delivery) | FastText-idf | 0.834±0.003 | 0.834±0.003 | 0.672 |
| Digikala (e-commerce) | LogReg-char+word | 0.791±0.003 | 0.617±0.005 | 0.585 |
| Digikala (e-commerce) | SVC-char+word | 0.785±0.002 | 0.607±0.005 | 0.575 |
| Digikala (e-commerce) | SVC-word | 0.791±0.003 | 0.606±0.005 | 0.583 |
| Digikala (e-commerce) | SVC-char | 0.783±0.002 | 0.587±0.005 | 0.567 |
| Digikala (e-commerce) | NB-word | 0.772±0.003 | 0.518±0.003 | 0.534 |
| Digikala (e-commerce) | FastText-mean | 0.759±0.003 | 0.517±0.002 | 0.508 |
| Digikala (e-commerce) | FastText-idf | 0.760±0.003 | 0.516±0.003 | 0.512 |
| DeepSentiPers (digital opinions) | SVC-char+word | 0.718±0.010 | 0.620±0.015 | 0.505 |
| DeepSentiPers (digital opinions) | LogReg-char+word | 0.724±0.012 | 0.616±0.013 | 0.515 |
| DeepSentiPers (digital opinions) | SVC-char | 0.715±0.008 | 0.613±0.015 | 0.499 |
| DeepSentiPers (digital opinions) | SVC-word | 0.707±0.011 | 0.595±0.017 | 0.482 |
| DeepSentiPers (digital opinions) | NB-word | 0.667±0.011 | 0.468±0.010 | 0.402 |
| DeepSentiPers (digital opinions) | FastText-idf | 0.517±0.014 | 0.319±0.019 | 0.132 |
| DeepSentiPers (digital opinions) | FastText-mean | 0.513±0.014 | 0.309±0.020 | 0.127 |

## Table 3. Zero-shot leave-one-domain-out transfer

| target domain | best model (0-shot) | accuracy | macro-F1 | MCC |
|---|---|---|---|---|
| SnappFood (food delivery) | SVC-word | 0.742 | 0.508 | 0.514 |
| Digikala (e-commerce) | SVC-word | 0.741 | 0.546 | 0.479 |
| DeepSentiPers (digital opinions) | SVC-char+word | 0.470 | 0.365 | 0.171 |

## Table 4. Few-shot transfer curve (SVC char+word)

| target | k (per class) | accuracy | macro-F1 |
|---|---|---|---|
| SnappFood (food delivery) | 0 | 0.725±0.003 | 0.499±0.002 |
| SnappFood (food delivery) | 5 | 0.733±0.007 | 0.504±0.005 |
| SnappFood (food delivery) | 25 | 0.741±0.012 | 0.508±0.009 |
| SnappFood (food delivery) | 100 | 0.764±0.003 | 0.520±0.002 |
| SnappFood (food delivery) | 500 | 0.792±0.003 | 0.534±0.002 |
| Digikala (e-commerce) | 0 | 0.734±0.004 | 0.545±0.002 |
| Digikala (e-commerce) | 5 | 0.734±0.004 | 0.545±0.003 |
| Digikala (e-commerce) | 25 | 0.733±0.004 | 0.549±0.001 |
| Digikala (e-commerce) | 100 | 0.727±0.003 | 0.556±0.002 |
| Digikala (e-commerce) | 500 | 0.709±0.003 | 0.571±0.003 |
| DeepSentiPers (digital opinions) | 0 | 0.470±0.012 | 0.365±0.013 |
| DeepSentiPers (digital opinions) | 5 | 0.472±0.011 | 0.368±0.015 |
| DeepSentiPers (digital opinions) | 25 | 0.475±0.013 | 0.377±0.016 |
| DeepSentiPers (digital opinions) | 100 | 0.488±0.015 | 0.405±0.020 |
| DeepSentiPers (digital opinions) | 500 | 0.538±0.006 | 0.472±0.009 |

## Table 5. Preprocessing ablation (macro-F1, 5-fold CV)

| config | macro-F1 deepsentipers-char | macro-F1 deepsentipers-word | macro-F1 digikala-char | macro-F1 digikala-word | macro-F1 snappfood-char | macro-F1 snappfood-word |
|---|---|---|---|---|---|---|
| full (default) | 0.6174 | 0.6014 | 0.5846 | 0.6052 | 0.8515 | 0.8536 |
| keep-emoji | 0.6174 | 0.6014 | 0.5845 | 0.6052 | 0.8515 | 0.8536 |
| no-arabic-chars | 0.6105 | 0.6002 | 0.5860 | 0.6052 | 0.8505 | 0.8536 |
| no-diacritics | 0.6174 | 0.6014 | 0.5835 | 0.6035 | 0.8515 | 0.8536 |
| no-digits | 0.6174 | 0.6014 | 0.5846 | 0.6052 | 0.8515 | 0.8536 |
| no-hazm-normaliser | 0.6106 | 0.5917 | 0.5845 | 0.6053 | 0.8512 | 0.8522 |
| no-repeat-collapse | 0.6167 | 0.6013 | 0.5843 | 0.6026 | 0.8520 | 0.8536 |
| no-url-tagging | 0.6174 | 0.6013 | 0.5848 | 0.6049 | 0.8515 | 0.8536 |
| with-stopwords | 0.6139 | 0.6057 | 0.5758 | 0.6005 | 0.8513 | 0.8522 |

## Table 6. McNemar significance tests (paired, alpha = 0.05)

| experiment | test | model A | model B | n | n significant | targets |
|---|---|---|---|---|---|---|
| LODO-mcnemar | mcnemar | NB-word | SVC-word | 75 | 51 | deepsentipers, digikala, snappfood |
| LODO-mcnemar | mcnemar | SVC-char | SVC-word | 75 | 55 | deepsentipers, digikala, snappfood |
| LODO-mcnemar | mcnemar | SVC-char+word | SVC-word | 75 | 55 | deepsentipers, digikala, snappfood |
| in-domain | mcnemar | LogReg-char+word | SVC-word | 9 | 6 | deepsentipers, digikala, snappfood |
| in-domain | mcnemar | NB-word | SVC-word | 9 | 7 | deepsentipers, digikala, snappfood |
| in-domain | mcnemar | SVC-char | SVC-word | 9 | 4 | deepsentipers, digikala, snappfood |
| in-domain | mcnemar | SVC-char+word | SVC-word | 9 | 8 | deepsentipers, digikala, snappfood |

## Table 7. Paired bootstrap of the few-shot gain (Delta macro-F1 vs 0-shot, 1000 replicates)

| target | model | shot | d macro-F1 | CI low | CI high | p (bootstrap) |
|---|---|---|---|---|---|---|
| deepsentipers | SVC-char+word | 5 | 0.0033 | -0.0079 | 0.0170 | 0.4220 |
| deepsentipers | SVC-char+word | 25 | 0.0116 | -0.0055 | 0.0342 | 0.1600 |
| deepsentipers | SVC-char+word | 100 | 0.0401 | 0.0079 | 0.0678 | 0.0030 |
| deepsentipers | SVC-char+word | 500 | 0.1063 | 0.0703 | 0.1496 | 0.0000 |
| digikala | SVC-char+word | 5 | 0.0004 | -0.0023 | 0.0036 | 0.7030 |
| digikala | SVC-char+word | 25 | 0.0040 | -0.0017 | 0.0101 | 0.1430 |
| digikala | SVC-char+word | 100 | 0.0113 | 0.0043 | 0.0187 | 0.0010 |
| digikala | SVC-char+word | 500 | 0.0264 | 0.0144 | 0.0425 | 0.0000 |
| snappfood | SVC-char+word | 5 | 0.0072 | -0.0003 | 0.0189 | 0.0620 |
| snappfood | SVC-char+word | 25 | 0.0128 | -0.0102 | 0.0259 | 1.0000 |
| snappfood | SVC-char+word | 100 | 0.0318 | 0.0227 | 0.0404 | 0.0000 |
| snappfood | SVC-char+word | 500 | 0.0529 | 0.0452 | 0.0599 | 0.0000 |
| snappfood | SVC-word | 5 | 0.0063 | 0.0009 | 0.0145 | 0.0020 |
| snappfood | SVC-word | 25 | 0.0097 | -0.0024 | 0.0213 | 0.3930 |
| snappfood | SVC-word | 100 | 0.0275 | 0.0180 | 0.0365 | 0.0000 |
| snappfood | SVC-word | 500 | 0.0469 | 0.0397 | 0.0542 | 0.0000 |

## Table 8. Occlusion and negation behaviour

| domain | n test | negation: changed | negation: dAcc | intensifier: changed | intensifier: dAcc | emoji: changed | emoji: dAcc | acc w/ negation | acc w/o negation |
|---|---|---|---|---|---|---|---|---|---|
| deepsentipers | 1065 | 22 | -0.0076 | 54 | -0.0769 | 0 | 0.0000 | 0.6274 | 0.7419 |
| snappfood | 13988 | 101 | -0.0216 | 57 | -0.0119 | 0 | 0.0000 | 0.8304 | 0.8663 |
| digikala | 12581 | 191 | -0.0501 | 56 | -0.0097 | 0 | 0.0000 | 0.7244 | 0.8424 |

## Table 9. Fine-tuned Persian transformer (ALBERT-fa) on group-aware 80/20 splits (CPU-capped)

| domain | model | n_train | n_test | epochs | accuracy | macro-F1 | mcc | fit_s |
|---|---|---|---|---|---|---|---|---|
| Digikala (e-commerce) | albert-fa-base-v2 | 5400 | 3000 | 2 | 0.7117 | 0.5740 | 0.4862 | 2355.1000 |
| SnappFood (food delivery) | albert-fa-base-v2 | 5400 | 3000 | 2 | 0.8543 | 0.8539 | 0.7119 | 2833.8000 |
| DeepSentiPers (digital opinions) | albert-fa-base-v2 | 3832 | 1065 | 2 | 0.7239 | 0.6734 | 0.5472 | 1826.2000 |

## Table 10. Label granularity on DeepSentiPers (5 vs 3 vs 2 classes)

| task | features | n | accuracy | macro-F1 | mcc |
|---|---|---|---|---|---|
| 5-class | word | 5323 | 0.6205 | 0.4722 | 0.4365 |
| 5-class | char | 5323 | 0.6271 | 0.4767 | 0.4473 |
| 3-class | word | 5323 | 0.7058 | 0.6031 | 0.4810 |
| 3-class | char | 5323 | 0.7131 | 0.6093 | 0.4962 |
| 2-class | word | 3057 | 0.8678 | 0.7076 | 0.4621 |
| 2-class | char | 3057 | 0.8698 | 0.7313 | 0.4874 |

## Table 11. Single-source transfer (macro-F1) — contribution of each source domain

| target | digikala-word | digikala-char | snappfood-word | snappfood-char | deepsentipers-word | deepsentipers-char |
|---|---|---|---|---|---|---|
| deepsentipers | 0.4238 | 0.4004 | 0.2718 | 0.2731 |  |  |
| digikala |  |  | 0.4910 | 0.4778 | 0.5031 | 0.4954 |
| snappfood | 0.7683 | 0.7407 |  |  | 0.5272 | 0.5401 |
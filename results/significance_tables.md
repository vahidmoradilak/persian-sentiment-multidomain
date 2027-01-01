# Statistical significance tests

McNemar (exact binomial) is used for models compared on the same test split; Wilcoxon signed-rank compares the independent repeats of the few-shot study. alpha = 0.05.


## in-domain

| experiment | target | model_a | model_b | discordant_a_only | discordant_b_only | test | p_value | significant | shot | n_pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| in-domain | deepsentipers | LogReg-char+word | SVC-word | 302.0 | 192.0 | mcnemar | 0.0 | True |  |  |
| in-domain | deepsentipers | LogReg-char+word | SVC-word | 290.0 | 192.0 | mcnemar | 1e-05 | True |  |  |
| in-domain | deepsentipers | LogReg-char+word | SVC-word | 298.0 | 220.0 | mcnemar | 0.0007 | True |  |  |
| in-domain | deepsentipers | NB-word | SVC-word | 321.0 | 548.0 | mcnemar | 0.0 | True |  |  |
| in-domain | deepsentipers | NB-word | SVC-word | 333.0 | 517.0 | mcnemar | 0.0 | True |  |  |
| in-domain | deepsentipers | NB-word | SVC-word | 323.0 | 538.0 | mcnemar | 0.0 | True |  |  |
| in-domain | deepsentipers | SVC-char | SVC-word | 418.0 | 374.0 | mcnemar | 0.12647 | False |  |  |
| in-domain | deepsentipers | SVC-char | SVC-word | 426.0 | 374.0 | mcnemar | 0.0713 | False |  |  |
| in-domain | deepsentipers | SVC-char | SVC-word | 430.0 | 397.0 | mcnemar | 0.2658 | False |  |  |
| in-domain | deepsentipers | SVC-char+word | SVC-word | 258.0 | 197.0 | mcnemar | 0.00486 | True |  |  |
| in-domain | deepsentipers | SVC-char+word | SVC-word | 261.0 | 200.0 | mcnemar | 0.00514 | True |  |  |
| in-domain | deepsentipers | SVC-char+word | SVC-word | 277.0 | 219.0 | mcnemar | 0.01041 | True |  |  |
| in-domain | digikala | LogReg-char+word | SVC-word | 1536.0 | 1531.0 | mcnemar | 0.94242 | False |  |  |
| in-domain | digikala | LogReg-char+word | SVC-word | 1562.0 | 1517.0 | mcnemar | 0.42781 | False |  |  |
| in-domain | digikala | LogReg-char+word | SVC-word | 1480.0 | 1509.0 | mcnemar | 0.60856 | False |  |  |
| in-domain | digikala | NB-word | SVC-word | 2662.0 | 3873.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | NB-word | SVC-word | 2784.0 | 3909.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | NB-word | SVC-word | 2714.0 | 3896.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | SVC-char | SVC-word | 2706.0 | 3180.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | SVC-char | SVC-word | 2748.0 | 3172.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | SVC-char | SVC-word | 2718.0 | 3232.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | SVC-char+word | SVC-word | 1115.0 | 1513.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | SVC-char+word | SVC-word | 1101.0 | 1445.0 | mcnemar | 0.0 | True |  |  |
| in-domain | digikala | SVC-char+word | SVC-word | 1127.0 | 1446.0 | mcnemar | 0.0 | True |  |  |
| in-domain | snappfood | LogReg-char+word | SVC-word | 1804.0 | 1372.0 | mcnemar | 0.0 | True |  |  |
| in-domain | snappfood | LogReg-char+word | SVC-word | 1714.0 | 1245.0 | mcnemar | 0.0 | True |  |  |
| in-domain | snappfood | LogReg-char+word | SVC-word | 1905.0 | 1428.0 | mcnemar | 0.0 | True |  |  |
| in-domain | snappfood | NB-word | SVC-word | 2866.0 | 2754.0 | mcnemar | 0.13869 | False |  |  |
| in-domain | snappfood | NB-word | SVC-word | 2846.0 | 2735.0 | mcnemar | 0.1409 | False |  |  |
| in-domain | snappfood | NB-word | SVC-word | 2891.0 | 2716.0 | mcnemar | 0.02013 | True |  |  |

... 6 more rows in significance_tests.csv

## LODO-mcnemar

| experiment | target | model_a | model_b | discordant_a_only | discordant_b_only | test | p_value | significant | shot | n_pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 80.0 | 51.0 | mcnemar | 0.01412 | True | 0.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 79.0 | 78.0 | mcnemar | 1.0 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 77.0 | 61.0 | mcnemar | 0.20147 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 72.0 | 74.0 | mcnemar | 0.93408 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 64.0 | 63.0 | mcnemar | 1.0 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 77.0 | 65.0 | mcnemar | 0.356 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 59.0 | 86.0 | mcnemar | 0.03048 | True | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 76.0 | 79.0 | mcnemar | 0.87244 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 69.0 | 86.0 | mcnemar | 0.19858 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 76.0 | 76.0 | mcnemar | 1.0 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 39.0 | 29.0 | mcnemar | 0.27499 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 19.0 | 42.0 | mcnemar | 0.00444 | True | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 39.0 | 36.0 | mcnemar | 0.81755 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 33.0 | 35.0 | mcnemar | 0.9036 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 33.0 | 38.0 | mcnemar | 0.63531 | False | 0.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 75.0 | 48.0 | mcnemar | 0.01869 | True | 5.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 78.0 | 78.0 | mcnemar | 1.0 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 73.0 | 62.0 | mcnemar | 0.3895 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 73.0 | 73.0 | mcnemar | 1.0 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | NB-word | SVC-word | 63.0 | 69.0 | mcnemar | 0.66359 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 81.0 | 66.0 | mcnemar | 0.24813 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 59.0 | 86.0 | mcnemar | 0.03048 | True | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 78.0 | 84.0 | mcnemar | 0.69457 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 70.0 | 89.0 | mcnemar | 0.15321 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char | SVC-word | 73.0 | 75.0 | mcnemar | 0.93452 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 39.0 | 29.0 | mcnemar | 0.27499 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 18.0 | 41.0 | mcnemar | 0.00379 | True | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 45.0 | 39.0 | mcnemar | 0.58565 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 35.0 | 35.0 | mcnemar | 1.0 | False | 5.0 |  |
| LODO-mcnemar | deepsentipers | SVC-char+word | SVC-word | 31.0 | 41.0 | mcnemar | 0.28878 | False | 5.0 |  |

... 195 more rows in significance_tests.csv

## LODO-fewshot

| experiment | target | model_a | model_b | discordant_a_only | discordant_b_only | test | p_value | significant | shot | n_pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| LODO-fewshot | deepsentipers | NB-word@5shot | NB-word@0shot |  |  | wilcoxon | 0.3125 | False | 5.0 | 5.0 |
| LODO-fewshot | deepsentipers | NB-word@25shot | NB-word@0shot |  |  | wilcoxon | 1.0 | False | 25.0 | 5.0 |
| LODO-fewshot | deepsentipers | NB-word@100shot | NB-word@0shot |  |  | wilcoxon | 0.0625 | False | 100.0 | 5.0 |
| LODO-fewshot | deepsentipers | NB-word@500shot | NB-word@0shot |  |  | wilcoxon | 0.0625 | False | 500.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char@5shot | SVC-char@0shot |  |  | wilcoxon | 0.625 | False | 5.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char@25shot | SVC-char@0shot |  |  | wilcoxon | 0.125 | False | 25.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char@100shot | SVC-char@0shot |  |  | wilcoxon | 0.0625 | False | 100.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char@500shot | SVC-char@0shot |  |  | wilcoxon | 0.0625 | False | 500.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char+word@5shot | SVC-char+word@0shot |  |  | wilcoxon | 0.0625 | False | 5.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char+word@25shot | SVC-char+word@0shot |  |  | wilcoxon | 0.0625 | False | 25.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char+word@100shot | SVC-char+word@0shot |  |  | wilcoxon | 0.0625 | False | 100.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-char+word@500shot | SVC-char+word@0shot |  |  | wilcoxon | 0.0625 | False | 500.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-word@5shot | SVC-word@0shot |  |  | wilcoxon | 0.8125 | False | 5.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-word@25shot | SVC-word@0shot |  |  | wilcoxon | 0.0625 | False | 25.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-word@100shot | SVC-word@0shot |  |  | wilcoxon | 0.0625 | False | 100.0 | 5.0 |
| LODO-fewshot | deepsentipers | SVC-word@500shot | SVC-word@0shot |  |  | wilcoxon | 0.0625 | False | 500.0 | 5.0 |
| LODO-fewshot | digikala | NB-word@5shot | NB-word@0shot |  |  | wilcoxon | 0.8125 | False | 5.0 | 5.0 |
| LODO-fewshot | digikala | NB-word@25shot | NB-word@0shot |  |  | wilcoxon | 0.625 | False | 25.0 | 5.0 |
| LODO-fewshot | digikala | NB-word@100shot | NB-word@0shot |  |  | wilcoxon | 0.0625 | False | 100.0 | 5.0 |
| LODO-fewshot | digikala | NB-word@500shot | NB-word@0shot |  |  | wilcoxon | 0.0625 | False | 500.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char@5shot | SVC-char@0shot |  |  | wilcoxon | 0.0625 | False | 5.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char@25shot | SVC-char@0shot |  |  | wilcoxon | 0.0625 | False | 25.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char@100shot | SVC-char@0shot |  |  | wilcoxon | 0.0625 | False | 100.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char@500shot | SVC-char@0shot |  |  | wilcoxon | 0.0625 | False | 500.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char+word@5shot | SVC-char+word@0shot |  |  | wilcoxon | 0.4375 | False | 5.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char+word@25shot | SVC-char+word@0shot |  |  | wilcoxon | 0.0625 | False | 25.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char+word@100shot | SVC-char+word@0shot |  |  | wilcoxon | 0.0625 | False | 100.0 | 5.0 |
| LODO-fewshot | digikala | SVC-char+word@500shot | SVC-char+word@0shot |  |  | wilcoxon | 0.0625 | False | 500.0 | 5.0 |
| LODO-fewshot | digikala | SVC-word@5shot | SVC-word@0shot |  |  | wilcoxon | 0.4375 | False | 5.0 | 5.0 |
| LODO-fewshot | digikala | SVC-word@25shot | SVC-word@0shot |  |  | wilcoxon | 0.0625 | False | 25.0 | 5.0 |

... 18 more rows in significance_tests.csv
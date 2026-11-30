# Test-split work, channels N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all timed on one machine.

| Method | Score | Iterations only | Cost per iteration | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|
| channels64-precond-score_only-r1 | 2.527 | 1.882 | 3.3 | 11.3 | 37 / 91 / 99 | 169 / 399 / 433 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.623 | 1.076 | 24.9 | 108.8 | 6 / 13 / 14 | 264 / 445 / 471 | 0 |
| AMG-PCG (smoothed aggregation) | 2.679 | 1.339 | 16.8 | 79.5 | 9 / 26 / 40 | 239 / 533 / 799 | 0 |
| channels64-precond-ours-r2 | 2.737 | 1.427 | 12.7 | 174.8 | 18 / 28 / 32 | 421 / 551 / 606 | 0 |
| channels64-precond-ours-r3 | 2.780 | 1.555 | 10.0 | 195.1 | 20 / 36 / 40 | 414 / 595 / 628 | 0 |
| channels64-precond-llm_only-r5 | 2.836 | 1.251 | 22.2 | 270.2 | 17 / 17 / 17 | 665 / 665 / 665 | 0 |
| channels64-precond-score_only-r2 | 2.844 | 1.317 | 21.8 | 211.4 | 13 / 20 / 24 | 508 / 679 / 748 | 0 |
| channels64-precond-ours-r5 | 2.898 | 1.450 | 15.7 | 308.6 | 19 / 28 / 31 | 625 / 775 / 825 | 0 |
| channels64-precond-ours-r1 | 2.916 | 2.060 | 3.3 | 325.3 | 63 / 132 / 154 | 594 / 888 / 982 | 0 |
| channels64-precond-llm_only-r3 | 2.917 | 1.582 | 19.7 | 34.1 | 25 / 42 / 48 | 551 / 913 / 1037 | 0 |
| channels64-precond-score_only-r5 | 2.920 | 1.356 | 26.7 | 191.8 | 14 / 24 / 28 | 580 / 844 / 969 | 0 |
| channels64-precond-ours-r4 | 2.942 | 1.472 | 13.3 | 418.0 | 15 / 28 / 34 | 633 / 819 / 898 | 2 |
| channels64-precond-llm_only-r1 | 2.954 | 2.205 | 4.1 | 67.4 | 84 / 185 / 196 | 500 / 1020 / 1079 | 1 |
| channels64-precond-score_only-r3 | 3.110 | 1.719 | 23.1 | 25.9 | 32 / 58 / 64 | 796 / 1422 / 1554 | 0 |
| channels64-precond-llm_only-r2 | 3.248 | 2.527 | 4.2 | 13.0 | 206 / 367 / 387 | 1089 / 1930 / 2034 | 3 |
| SGS-PCG | 3.382 | 2.678 | 4.1 | 0.0 | 147 / 377 / 1760 | 745 / 1910 / 8918 | 33 |
| channels64-precond-score_only-r4 | 3.596 | 2.000 | 32.2 | 588.9 | 59 / 110 / 124 | 2548 / 4241 / 4689 | 0 |
| Jacobi-PCG | 3.620 | 3.595 | 0.1 | 0.0 | 383 / 3085 / 50000 | 406 / 3273 / 53043 | 127 |
| channels64-precond-llm_only-r4 | 3.812 | 2.769 | 9.5 | 214.8 | 160 / 434 / 1851 | 1889 / 4751 / 19587 | 43 |
| tuned starting program | 3.847 | 3.318 | 2.4 | 0.1 | 294 / 2372 / 35354 | 991 / 8009 / 119355 | 111 |

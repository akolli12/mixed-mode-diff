# Test-split work, channels N = 64 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all timed on one machine.

| Method | Score | Iterations only | Cost per iteration | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|
| channels64-precond-score_only-r1 | 2.389 | 1.575 | 4.6 | 30.6 | 20 / 37 / 43 | 143 / 239 / 273 | 0 |
| channels64-precond-ours-r2 | 2.506 | 1.486 | 8.6 | 23.8 | 18 / 30 / 36 | 197 / 313 / 366 | 0 |
| channels64-precond-ours-r3 | 2.554 | 1.683 | 5.6 | 29.5 | 20 / 46 / 48 | 162 / 335 / 348 | 4 |
| AMG-PCG (Ruge-Stuben) | 2.565 | 1.021 | 23.0 | 113.2 | 6 / 12 / 12 | 257 / 390 / 402 | 0 |
| channels64-precond-llm_only-r5 | 2.584 | 1.246 | 18.5 | 40.4 | 17 / 16 / 16 | 371 / 352 / 352 | 0 |
| AMG-PCG (smoothed aggregation) | 2.598 | 1.258 | 15.9 | 80.4 | 8 / 20 / 36 | 216 / 427 / 690 | 0 |
| channels64-precond-llm_only-r3 | 2.703 | 1.367 | 18.4 | 51.0 | 16 / 23 / 26 | 361 / 497 / 565 | 0 |
| channels64-precond-llm_only-r1 | 2.711 | 1.902 | 4.6 | 63.2 | 44 / 86 / 98 | 309 / 541 / 608 | 0 |
| channels64-precond-ours-r5 | 2.803 | 1.576 | 13.7 | 68.2 | 19 / 35 / 40 | 347 / 582 / 648 | 5 |
| channels64-precond-ours-r1 | 2.849 | 1.774 | 4.9 | 349.4 | 36 / 63 / 73 | 565 / 722 / 781 | 0 |
| channels64-precond-score_only-r3 | 2.850 | 1.427 | 24.0 | 38.0 | 20 / 26 / 28 | 538 / 687 / 750 | 0 |
| channels64-precond-ours-r4 | 2.854 | 1.770 | 8.7 | 79.2 | 15 / 34 / 38 | 225 / 410 / 449 | 25 |
| channels64-precond-score_only-r2 | 2.862 | 1.583 | 16.4 | 35.8 | 13 / 24 / 26 | 263 / 454 / 489 | 17 |
| channels64-precond-llm_only-r2 | 2.886 | 2.260 | 3.1 | 18.2 | 108 / 200 / 218 | 463 / 844 / 918 | 0 |
| channels64-precond-score_only-r5 | 2.898 | 1.513 | 21.6 | 41.1 | 14 / 26 / 28 | 346 / 640 / 663 | 11 |
| SGS-PCG | 2.944 | 2.244 | 4.0 | 0.0 | 76 / 184 / 310 | 381 / 924 / 1556 | 2 |
| Jacobi-PCG | 2.978 | 2.961 | 0.0 | 0.0 | 194 / 504 / 2636 | 202 / 524 / 2742 | 65 |
| channels64-precond-score_only-r4 | 3.070 | 1.830 | 9.0 | 482.1 | 42 / 68 / 80 | 903 / 1169 / 1285 | 0 |
| channels64-precond-llm_only-r4 | 3.092 | 2.297 | 5.1 | 28.3 | 82 / 210 / 359 | 526 / 1305 / 2206 | 3 |
| tuned starting program | 3.255 | 2.714 | 2.5 | 0.1 | 148 / 380 / 9623 | 516 / 1319 / 33408 | 36 |

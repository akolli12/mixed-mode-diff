# Test-split work, channels N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| tuned starting program (untuned-amgv2-seed) | 2.427 | 2.281 | 1.131 | 11.5 / 5.8 | 98.2 | 12 / 14 / 15 | 248 / 273 / 286 | 0 |
| untuned-amgv2-seed | 2.464 | 2.329 | 1.131 | 11.6 / 5.8 | 120.6 | 12 / 14 / 15 | 272 / 297 / 310 | 0 |
| channels64-precond-llm_only-sonnet-r1 | 2.574 | – | 1.726 | 3.6 / – | 127.9 | 31 / 56 / 66 | 270 / 387 / 430 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.620 | 2.433 | 1.076 | 24.7 / 12.5 | 107.5 | 6 / 13 / 14 | 262 / 442 / 467 | 0 |
| AMG-PCG (smoothed aggregation) | 2.679 | 2.449 | 1.339 | 16.8 / 7.9 | 79.3 | 9 / 26 / 40 | 239 / 533 / 800 | 0 |
| channels64-precond-ours-sonnet-explore-r5 | 2.845 | – | 1.497 | 5.6 / – | 488.9 | 20 / 34 / 38 | 620 / 712 / 738 | 0 |
| SGS-PCG | 3.378 | 3.155 | 2.678 | 4.0 / 2.0 | 0.0 | 147 / 377 / 1760 | 738 / 1892 / 8834 | 33 |
| Jacobi-PCG | 3.619 | 3.674 | 3.595 | 0.1 / 0.2 | 0.0 | 383 / 3085 / 50000 | 405 / 3263 / 52876 | 127 |
| tuned starting program (channels64-precond-ours-sonnet-explore-r5) | 3.848 | – | 3.318 | 2.4 / – | 0.1 | 294 / 2372 / 35354 | 994 / 8036 / 119750 | 111 |

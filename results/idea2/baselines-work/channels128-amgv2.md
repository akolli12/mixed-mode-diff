# Test-split work, channels N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| check-amgv2-channels128 | 2.413 | 2.266 | 1.113 | 11.5 / 5.8 | 95.8 | 11 / 14 / 15 | 234 / 265 / 284 | 0 |
| tuned starting program (check-amgv2-channels128) | 2.417 | 2.269 | 1.113 | 11.7 / 5.8 | 97.0 | 11 / 14 / 15 | 236 / 268 / 287 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.601 | 2.431 | 1.076 | 23.4 / 12.5 | 106.4 | 6 / 13 / 14 | 253 / 423 / 447 | 0 |
| AMG-PCG (smoothed aggregation) | 2.677 | 2.448 | 1.339 | 16.8 / 7.9 | 78.3 | 9 / 26 / 40 | 238 / 531 / 798 | 0 |
| SGS-PCG | 3.380 | 3.155 | 2.678 | 4.0 / 2.0 | 0.0 | 147 / 377 / 1760 | 741 / 1900 / 8870 | 33 |
| Jacobi-PCG | 3.619 | 3.674 | 3.595 | 0.1 / 0.2 | 0.0 | 383 / 3085 / 50000 | 405 / 3262 / 52859 | 127 |

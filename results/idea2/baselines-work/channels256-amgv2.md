# Test-split work, channels N = 256 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| tuned starting program (check-amgv2-channels128) | 2.391 | 2.235 | 1.138 | 11.1 / 5.7 | 80.1 | 11 / 14 / 16 | 213 / 249 / 273 | 0 |
| check-amgv2-channels128 | 2.399 | 2.243 | 1.138 | 11.2 / 5.7 | 83.2 | 11 / 14 / 16 | 217 / 254 / 278 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.655 | 2.460 | 1.133 | 24.6 / 12.6 | 101.4 | 7 / 15 / 16 | 281 / 486 / 511 | 0 |
| AMG-PCG (smoothed aggregation) | 2.744 | 2.507 | 1.426 | 16.6 / 7.9 | 74.9 | 11 / 32 / 50 | 269 / 630 / 956 | 0 |
| Jacobi-PCG | 3.435 | 3.495 | 3.415 | 0.0 / 0.2 | 0.0 | 947 / 4236 / 2719 | 991 / 4431 / 2843 | 144 |
| SGS-PCG | 3.858 | 3.645 | 3.168 | 3.9 / 2.0 | 0.0 | 271 / 1945 / 5972 | 1328 / 9530 / 29262 | 104 |

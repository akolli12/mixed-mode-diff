# Test-split work, channels N = 64 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| tuned starting program (untuned-amgv2-seed) | 2.409 | 2.283 | 1.113 | 11.0 / 6.0 | 100.9 | 10 / 14 / 15 | 220 / 262 / 280 | 0 |
| untuned-amgv2-seed | 2.415 | 2.279 | 1.113 | 11.4 / 6.0 | 99.4 | 10 / 14 / 15 | 223 / 266 / 285 | 0 |
| channels64-precond-llm_only-sonnet-r1 | 2.425 | – | 1.753 | 3.2 / – | 26.8 | 31 / 58 / 71 | 157 / 272 / 325 | 0 |
| channels64-precond-ours-sonnet-explore-r5 | 2.429 | – | 1.544 | 4.1 / – | 86.3 | 20 / 36 / 42 | 188 / 270 / 301 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.565 | 2.401 | 1.021 | 23.3 / 12.4 | 109.4 | 6 / 12 / 12 | 255 / 389 / 402 | 0 |
| AMG-PCG (smoothed aggregation) | 2.602 | 2.405 | 1.258 | 15.8 / 7.9 | 85.2 | 8 / 20 / 36 | 220 / 430 / 691 | 0 |
| SGS-PCG | 2.944 | 2.721 | 2.244 | 4.0 / 2.0 | 0.0 | 76 / 184 / 310 | 381 / 926 / 1558 | 2 |
| Jacobi-PCG | 2.978 | 3.041 | 2.961 | 0.0 / 0.2 | 0.0 | 194 / 504 / 2636 | 202 / 524 / 2742 | 65 |
| tuned starting program (channels64-precond-ours-sonnet-explore-r5) | 3.252 | – | 2.714 | 2.5 / – | 0.2 | 148 / 380 / 9623 | 513 / 1312 / 33220 | 36 |

# Test-split work, channels N = 256 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| tuned starting program (untuned-amgv2-seed) | 2.391 | 2.251 | 1.170 | 10.2 / 5.7 | 79.6 | 13 / 15 / 17 | 226 / 248 / 271 | 0 |
| untuned-amgv2-seed | 2.419 | 2.259 | 1.170 | 11.1 / 5.7 | 82.7 | 13 / 15 / 17 | 240 / 264 / 289 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.657 | 2.463 | 1.133 | 24.6 / 12.6 | 103.0 | 7 / 15 / 16 | 282 / 487 / 513 | 0 |
| AMG-PCG (smoothed aggregation) | 2.677 | 2.505 | 1.426 | 13.7 / 7.9 | 73.9 | 11 / 32 / 50 | 236 / 538 / 810 | 0 |
| channels64-precond-llm_only-sonnet-r1 | 3.197 | – | 1.708 | 4.5 / – | 1285.6 | 31 / 52 / 63 | 1455 / 1570 / 1630 | 0 |
| Jacobi-PCG | 3.437 | 3.495 | 3.415 | 0.1 / 0.2 | 0.0 | 947 / 4236 / 2719 | 996 / 4454 / 2858 | 144 |
| channels64-precond-ours-sonnet-explore-r5 | 3.808 | – | 1.472 | 14.6 / – | 5952.1 | 20 / 30 / 30 | 6264 / 6427 / 6427 | 0 |
| SGS-PCG | 3.857 | 3.645 | 3.168 | 3.9 / 2.0 | 0.0 | 271 / 1945 / 5972 | 1326 / 9517 / 29223 | 104 |
| tuned starting program (channels64-precond-ours-sonnet-explore-r5) | 4.037 | – | 3.447 | 2.9 / – | 0.1 | 632 / 3770 / 4123 | 2458 / 14673 / 16048 | 144 |

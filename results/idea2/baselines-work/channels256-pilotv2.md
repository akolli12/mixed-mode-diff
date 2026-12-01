# Test-split work, channels N = 256 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| pilot-amgv2-channels256-precond-ours-sonnet-explore | 2.345 | 2.185 | 1.106 | 11.1 / 5.8 | 66.5 | 11 / 13 / 15 | 199 / 224 / 248 | 0 |
| tuned starting program (pilot-amgv2-channels256-precond-ours-sonnet-explore) | 2.389 | 2.230 | 1.137 | 11.1 / 5.7 | 78.3 | 11 / 14 / 16 | 212 / 248 / 272 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.653 | 2.439 | 1.133 | 25.5 / 12.6 | 88.0 | 7 / 15 / 16 | 273 / 485 / 512 | 0 |
| AMG-PCG (smoothed aggregation) | 2.739 | 2.499 | 1.426 | 16.6 / 7.9 | 69.5 | 11 / 32 / 50 | 263 / 624 / 950 | 0 |
| Jacobi-PCG | 3.436 | 3.495 | 3.415 | 0.0 / 0.2 | 0.0 | 947 / 4236 / 2719 | 994 / 4443 / 2852 | 144 |
| SGS-PCG | 3.858 | 3.645 | 3.168 | 3.9 / 2.0 | 0.0 | 271 / 1945 / 5972 | 1329 / 9535 / 29279 | 104 |

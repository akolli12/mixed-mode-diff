# Test-split work, channels N = 256 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| pilot-amgv2-channels256-precond-ours-sonnet-explore | 2.345 | 2.191 | 1.106 | 10.9 / 5.8 | 68.7 | 11 / 13 / 15 | 200 / 224 / 248 | 0 |
| tuned starting program (pilot-amgv2-channels256-precond-ours-sonnet-explore) | 2.395 | 2.244 | 1.137 | 11.0 / 5.7 | 83.6 | 11 / 14 / 16 | 215 / 251 / 275 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=500 | 2.414 | 2.298 | 1.157 | 9.8 / 5.6 | 103.5 | 12 / 15 / 17 | 233 / 266 / 288 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=300 | 2.421 | 2.304 | 1.165 | 9.9 / 5.6 | 104.1 | 12 / 15 / 17 | 235 / 267 / 289 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=100 | 2.422 | 2.300 | 1.182 | 9.8 / 5.5 | 99.8 | 12 / 16 / 18 | 229 / 272 / 294 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=700 | 2.428 | 2.314 | 1.157 | 9.9 / 5.6 | 110.8 | 12 / 15 / 17 | 241 / 274 / 296 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=1000 | 2.428 | 2.315 | 1.157 | 9.8 / 5.6 | 111.3 | 12 / 15 / 17 | 241 / 274 / 296 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.626 | 2.456 | 1.133 | 22.6 / 12.6 | 99.0 | 7 / 15 / 16 | 264 / 453 / 477 | 0 |
| AMG-PCG (smoothed aggregation) | 2.739 | 2.506 | 1.426 | 16.4 / 7.9 | 74.6 | 11 / 32 / 50 | 266 / 624 / 946 | 0 |
| Jacobi-PCG | 3.438 | 3.495 | 3.415 | 0.1 / 0.2 | 0.0 | 947 / 4236 / 2719 | 998 / 4461 / 2863 | 144 |
| SGS-PCG | 3.858 | 3.645 | 3.168 | 3.9 / 2.0 | 0.0 | 271 / 1945 / 5972 | 1328 / 9529 / 29261 | 104 |

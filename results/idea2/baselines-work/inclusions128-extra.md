# Test-split work, inclusions N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| tuned starting program (untuned-amgv2-seed) | 2.349 | 2.189 | 1.071 | 11.8 / 5.9 | 72.9 | 12 / 11 / 12 | 226 / 214 / 220 | 0 |
| untuned-amgv2-seed | 2.351 | 2.194 | 1.071 | 11.7 / 5.9 | 74.6 | 12 / 11 / 12 | 227 / 214 / 221 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.617 | 2.426 | 1.073 | 24.9 / 12.5 | 104.3 | 6 / 13 / 13 | 260 / 441 / 441 | 0 |
| channels64-precond-llm_only-sonnet-r1 | 2.673 | – | 1.855 | 3.6 / – | 125.0 | 31 / 83 / 123 | 268 / 508 / 693 | 0 |
| channels64-precond-ours-sonnet-explore-r5 | 2.852 | – | 1.572 | 5.0 / – | 474.0 | 20 / 43 / 56 | 594 / 733 / 814 | 0 |
| AMG-PCG (smoothed aggregation) | 2.996 | 2.746 | 1.691 | 16.6 / 7.9 | 77.4 | 9 / 67 / 204 | 236 / 1259 / 3683 | 0 |
| Jacobi-PCG | 3.461 | 3.516 | 3.436 | 0.1 / 0.2 | 0.0 | 382 / 3190 / 6084 | 404 / 3380 / 6447 | 128 |
| SGS-PCG | 3.652 | 3.425 | 2.947 | 4.1 / 2.0 | 0.0 | 146 / 1065 / 3214 | 742 / 5395 / 16288 | 90 |
| tuned starting program (channels64-precond-ours-sonnet-explore-r5) | 3.820 | – | 3.286 | 2.4 / – | 0.1 | 292 / 2295 / 3612 | 999 / 7847 / 12351 | 112 |

# Test-split work, channels N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| AMG SA ε=0.08 fwd/bwd GS | 2.423 | 2.307 | 1.142 | 10.1 / 5.6 | 110.4 | 11 / 14 / 16 | 232 / 266 / 288 | 0 |
| pilot-amg-channels128-precond-ours-sonnet | 2.439 | 2.276 | 1.259 | 11.1 / 6.3 | 52.6 | 10 / 20 / 27 | 173 / 294 / 378 | 0 |
| tuned starting program (pilot-amg-channels128-precond-ours-sonnet) | 2.472 | 2.367 | 1.321 | 10.9 / 7.9 | 40.2 | 8 / 24 / 47 | 136 / 332 / 600 | 0 |
| AMG SA ε=0.08 W-cycle | 2.494 | 2.365 | 0.925 | 22.6 / 13.2 | 112.0 | 6 / 9 / 10 | 254 / 325 / 336 | 0 |
| AMG SA ε=0.08 | 2.509 | 2.345 | 1.064 | 17.2 / 8.5 | 110.8 | 9 / 12 / 14 | 275 / 330 / 366 | 0 |
| AMG RS θ=0.25 fwd/bwd GS | 2.513 | 2.366 | 1.141 | 14.9 / 8.1 | 104.6 | 8 / 15 / 16 | 232 / 343 / 359 | 0 |
| AMG SA ε=0.0 fwd/bwd GS | 2.578 | 2.406 | 1.444 | 9.6 / 5.2 | 74.5 | 11 / 32 / 52 | 191 / 419 / 626 | 0 |
| AMG RS θ=0.5 fwd/bwd GS | 2.587 | 2.430 | 1.240 | 14.8 / 8.2 | 105.4 | 7 / 18 / 20 | 216 / 391 / 422 | 0 |
| AMG RS θ=0.25 W-cycle | 2.587 | 2.432 | 0.802 | 43.4 / 25.1 | 104.5 | 5 / 6 / 7 | 326 / 393 / 415 | 0 |
| AMG SA ε=0.0 W-cycle | 2.602 | 2.403 | 1.170 | 20.1 / 10.3 | 78.1 | 6 / 18 / 27 | 205 / 448 / 648 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.621 | 2.431 | 1.076 | 24.9 / 12.5 | 106.3 | 6 / 13 / 14 | 262 / 443 / 469 | 0 |
| AMG-PCG (smoothed aggregation) | 2.676 | 2.449 | 1.339 | 16.6 / 7.9 | 79.0 | 9 / 26 / 40 | 238 / 529 / 794 | 0 |
| AMG RS θ=0.5 | 2.707 | 2.503 | 1.186 | 24.9 / 12.6 | 105.0 | 6 / 16 / 18 | 261 / 520 / 572 | 0 |
| AMG RS θ=0.25 2× sym GS | 2.771 | 2.534 | 1.021 | 44.9 / 21.3 | 105.3 | 6 / 12 / 12 | 358 / 656 / 679 | 0 |
| AMG SA ε=0.0 2× sym GS | 2.820 | 2.537 | 1.254 | 30.7 / 13.2 | 80.7 | 8 / 21 / 34 | 335 / 747 / 1144 | 0 |
| AMG SA ε=0.25 fwd/bwd GS | 3.048 | 3.545 | 1.835 | 13.6 / 48.5 | 84.0 | 9 / 82 / 130 | 215 / 1281 / 1975 | 0 |
| AMG SA ε=0.25 | 3.073 | 3.443 | 1.707 | 19.8 / 50.8 | 82.2 | 6 / 62 / 93 | 207 / 1373 / 2019 | 0 |
| SGS-PCG | 3.380 | 3.155 | 2.678 | 4.0 / 2.0 | 0.0 | 147 / 377 / 1760 | 742 / 1902 / 8880 | 33 |
| Jacobi-PCG | 3.619 | 3.674 | 3.595 | 0.1 / 0.2 | 0.0 | 383 / 3085 / 50000 | 406 / 3267 / 52937 | 127 |

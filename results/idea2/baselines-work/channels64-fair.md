# Test-split work, channels N = 64 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| AMG SA ε=0.08 fwd/bwd GS | 2.417 | 2.319 | 1.112 | 9.8 / 5.8 | 120.3 | 10 / 14 / 15 | 229 / 266 / 283 | 0 |
| AMG RS θ=0.25 fwd/bwd GS | 2.473 | 2.352 | 1.087 | 13.9 / 8.1 | 113.0 | 7 / 13 / 14 | 217 / 307 / 322 | 0 |
| AMG SA ε=0.08 | 2.481 | 2.348 | 1.016 | 16.4 / 8.7 | 121.3 | 8 / 11 / 12 | 252 / 312 / 330 | 0 |
| pilot-amg-channels128-precond-ours-sonnet | 2.497 | 2.299 | 1.365 | 10.4 / 5.4 | 44.6 | 10 / 25 / 48 | 158 / 329 / 596 | 0 |
| AMG SA ε=0.08 W-cycle | 2.503 | 2.388 | 0.931 | 22.5 / 13.8 | 117.2 | 6 / 9 / 10 | 258 / 329 / 352 | 0 |
| AMG SA ε=0.0 fwd/bwd GS | 2.512 | 2.360 | 1.364 | 9.3 / 5.2 | 78.2 | 10 / 26 / 46 | 181 / 352 / 548 | 0 |
| AMG RS θ=0.5 fwd/bwd GS | 2.530 | 2.399 | 1.168 | 14.1 / 8.1 | 112.8 | 7 / 15 / 17 | 218 / 339 / 369 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.569 | 2.407 | 1.021 | 23.4 / 12.4 | 113.2 | 6 / 12 / 12 | 259 / 393 / 406 | 0 |
| AMG SA ε=0.0 W-cycle | 2.572 | 2.392 | 1.146 | 19.2 / 10.2 | 81.5 | 6 / 16 / 28 | 203 / 405 / 657 | 0 |
| AMG RS θ=0.25 W-cycle | 2.575 | 2.439 | 0.814 | 39.4 / 24.0 | 111.7 | 5 / 7 / 7 | 314 / 395 / 395 | 0 |
| tuned starting program (pilot-amg-channels128-precond-ours-sonnet) | 2.585 | 2.346 | 1.252 | 17.1 / 8.0 | 53.7 | 7 / 20 / 38 | 180 / 415 / 740 | 0 |
| AMG-PCG (smoothed aggregation) | 2.602 | 2.403 | 1.258 | 15.9 / 7.9 | 83.6 | 8 / 20 / 36 | 219 / 431 / 693 | 0 |
| AMG RS θ=0.5 | 2.639 | 2.466 | 1.110 | 23.5 / 12.5 | 114.3 | 6 / 14 / 15 | 262 / 458 / 482 | 0 |
| AMG SA ε=0.25 fwd/bwd GS | 2.648 | 2.723 | 1.437 | 11.9 / 14.9 | 85.7 | 9 / 28 / 40 | 201 / 452 / 594 | 0 |
| AMG SA ε=0.25 | 2.688 | 2.675 | 1.320 | 17.9 / 17.2 | 84.5 | 6 / 22 / 30 | 198 / 490 / 660 | 0 |
| AMG RS θ=0.25 2× sym GS | 2.711 | 2.504 | 0.965 | 42.1 / 21.1 | 112.8 | 5 / 10 / 11 | 328 / 544 / 587 | 0 |
| AMG SA ε=0.0 2× sym GS | 2.723 | 2.466 | 1.170 | 29.2 / 13.2 | 74.1 | 7 / 18 / 31 | 285 / 602 / 1009 | 0 |
| SGS-PCG | 2.943 | 2.721 | 2.244 | 4.0 / 2.0 | 0.0 | 76 / 184 / 310 | 380 / 924 / 1554 | 2 |
| Jacobi-PCG | 2.978 | 3.041 | 2.961 | 0.0 / 0.2 | 0.0 | 194 / 504 / 2636 | 202 / 524 / 2742 | 65 |

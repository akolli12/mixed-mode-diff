# Test-split work, channels N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| pilot-amgv2-channels256-precond-ours-sonnet-explore | 2.277 | 2.290 | 1.069 | 7.2 / 7.7 | 92.8 | 10 / 12 / 14 | 175 / 191 / 203 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r1 | 2.343 | 2.319 | 1.192 | 7.2 / 6.4 | 91.4 | 11 / 16 / 17 | 181 / 218 / 230 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r3 | 2.361 | 2.275 | 1.069 | 11.2 / 7.7 | 86.2 | 10 / 12 / 14 | 208 / 233 / 251 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r3 | 2.377 | 2.237 | 1.097 | 11.7 / 6.5 | 78.7 | 10 / 13 / 14 | 206 / 244 / 257 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r1 | 2.378 | 2.296 | 1.069 | 11.2 / 7.7 | 95.3 | 10 / 12 / 14 | 217 / 242 / 260 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r2 | 2.380 | 2.224 | 1.106 | 11.4 / 5.8 | 80.5 | 10 / 13 / 15 | 205 / 242 / 267 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r2 | 2.388 | 2.286 | 1.069 | 12.1 / 7.7 | 91.0 | 10 / 12 / 14 | 222 / 248 / 267 | 0 |
| tuned starting program (channels256-amgv2pilot-precond-ours-sonnet-struct-r1) | 2.393 | 2.292 | 1.069 | 12.0 / 7.7 | 93.9 | 10 / 12 / 14 | 224 / 250 / 270 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=100 | 2.417 | 2.297 | 1.136 | 10.2 / 5.6 | 107.6 | 11 / 14 / 16 | 230 / 264 / 286 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=300 | 2.419 | 2.301 | 1.131 | 10.2 / 5.6 | 110.4 | 11 / 14 / 16 | 234 / 267 / 290 | 0 |
| tuned starting program (channels256-amgv2-precond-ours-sonnet-struct-r1) | 2.423 | 2.279 | 1.113 | 11.6 / 5.8 | 101.3 | 11 / 13 / 15 | 240 / 265 / 290 | 0 |
| AMG SA ε=0.08 fwd/bwd GS | 2.427 | 2.312 | 1.142 | 10.1 / 5.6 | 112.6 | 11 / 14 / 16 | 235 / 268 / 290 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=500 | 2.447 | 2.367 | 1.090 | 11.1 / 7.3 | 130.9 | 10 / 12 / 14 | 252 / 282 / 294 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=700 | 2.454 | 2.379 | 1.081 | 11.0 / 7.3 | 139.2 | 10 / 12 / 13 | 259 / 283 / 296 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=1000 | 2.455 | 2.379 | 1.081 | 11.0 / 7.3 | 139.7 | 10 / 12 / 13 | 260 / 284 / 296 | 0 |
| AMG SA ε=0.08 W-cycle | 2.490 | 2.361 | 0.925 | 22.6 / 13.2 | 109.6 | 6 / 9 / 10 | 251 / 322 / 334 | 0 |
| AMG SA ε=0.08 | 2.504 | 2.340 | 1.064 | 17.2 / 8.5 | 107.9 | 9 / 12 / 14 | 271 / 326 / 362 | 0 |
| AMG RS θ=0.25 fwd/bwd GS | 2.510 | 2.363 | 1.141 | 14.8 / 8.1 | 102.9 | 8 / 15 / 16 | 230 / 340 / 356 | 0 |
| AMG SA ε=0.0 fwd/bwd GS | 2.577 | 2.411 | 1.444 | 9.5 / 5.2 | 77.1 | 11 / 32 / 52 | 192 / 418 / 622 | 0 |
| AMG RS θ=0.25 W-cycle | 2.582 | 2.432 | 0.802 | 42.6 / 25.1 | 104.9 | 5 / 6 / 7 | 323 / 389 / 410 | 0 |
| AMG RS θ=0.5 fwd/bwd GS | 2.585 | 2.428 | 1.240 | 14.8 / 8.2 | 104.2 | 7 / 18 / 20 | 215 / 389 / 421 | 0 |
| AMG SA ε=0.0 W-cycle | 2.604 | 2.404 | 1.170 | 20.2 / 10.3 | 78.5 | 6 / 18 / 27 | 206 / 450 / 652 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.622 | 2.427 | 1.076 | 25.1 / 12.5 | 104.1 | 6 / 13 / 14 | 261 / 444 / 470 | 0 |
| AMG-PCG (smoothed aggregation) | 2.676 | 2.448 | 1.339 | 16.7 / 7.9 | 78.5 | 9 / 26 / 40 | 238 / 529 / 795 | 0 |
| AMG RS θ=0.5 | 2.706 | 2.504 | 1.186 | 24.8 / 12.6 | 105.7 | 6 / 16 / 18 | 260 / 518 / 570 | 0 |
| AMG RS θ=0.25 2× sym GS | 2.773 | 2.538 | 1.021 | 44.9 / 21.3 | 108.2 | 6 / 12 / 12 | 361 / 659 / 682 | 0 |
| AMG SA ε=0.0 2× sym GS | 2.817 | 2.534 | 1.254 | 30.7 / 13.2 | 78.0 | 8 / 21 / 34 | 331 / 743 / 1139 | 0 |
| AMG SA ε=0.25 fwd/bwd GS | 3.049 | 3.545 | 1.835 | 13.7 / 48.5 | 80.8 | 9 / 82 / 130 | 213 / 1287 / 1985 | 0 |
| AMG SA ε=0.25 | 3.079 | 3.443 | 1.707 | 20.1 / 50.8 | 83.1 | 6 / 62 / 93 | 210 / 1390 / 2044 | 0 |
| SGS-PCG | 3.381 | 3.155 | 2.678 | 4.1 / 2.0 | 0.0 | 147 / 377 / 1760 | 743 / 1906 / 8901 | 33 |
| Jacobi-PCG | 3.619 | 3.674 | 3.595 | 0.1 / 0.2 | 0.0 | 383 / 3085 / 50000 | 405 / 3266 / 52932 | 127 |

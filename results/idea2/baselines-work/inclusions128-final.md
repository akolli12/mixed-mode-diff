# Test-split work, inclusions N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| channels256-amgv2-precond-ours-sonnet-struct-r3 | 2.296 | 2.192 | 1.045 | 10.4 / 6.6 | 70.9 | 10 / 11 / 12 | 185 / 196 / 208 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r2 | 2.339 | 2.184 | 1.056 | 11.7 / 5.9 | 74.0 | 10 / 12 / 12 | 201 / 220 / 226 | 0 |
| tuned starting program (channels256-amgv2-precond-ours-sonnet-struct-r2) | 2.352 | 2.198 | 1.055 | 11.8 / 5.9 | 78.8 | 11 / 11 / 12 | 220 / 220 / 227 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=100 | 2.388 | 2.277 | 1.084 | 10.3 / 5.7 | 107.3 | 11 / 12 / 12 | 232 / 248 / 248 | 0 |
| AMG SA ε=0.08 fwd/bwd GS | 2.389 | 2.277 | 1.089 | 10.3 / 5.8 | 106.3 | 11 / 12 / 13 | 231 / 247 / 253 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=300 | 2.391 | 2.278 | 1.081 | 10.4 / 5.7 | 108.4 | 11 / 12 / 12 | 234 / 245 / 245 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=500 | 2.419 | 2.328 | 1.060 | 10.7 / 6.4 | 127.7 | 10 / 12 / 12 | 245 / 263 / 263 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=700 | 2.438 | 2.370 | 1.048 | 11.3 / 7.7 | 136.8 | 10 / 11 / 11 | 260 / 272 / 272 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=1000 | 2.441 | 2.373 | 1.048 | 11.3 / 7.7 | 138.4 | 10 / 11 / 11 | 262 / 274 / 274 | 0 |
| AMG SA ε=0.08 W-cycle | 2.468 | 2.347 | 0.879 | 23.6 / 14.1 | 107.8 | 6 / 8 / 8 | 255 / 304 / 304 | 0 |
| AMG SA ε=0.08 | 2.475 | 2.318 | 1.014 | 17.5 / 8.7 | 107.5 | 9 / 11 / 11 | 274 / 311 / 311 | 0 |
| AMG RS θ=0.25 fwd/bwd GS | 2.502 | 2.354 | 1.123 | 15.0 / 8.1 | 103.6 | 8 / 14 / 14 | 232 / 336 / 336 | 0 |
| AMG RS θ=0.25 W-cycle | 2.575 | 2.419 | 0.785 | 43.7 / 25.1 | 102.8 | 5 / 6 / 6 | 326 / 371 / 371 | 0 |
| AMG RS θ=0.5 fwd/bwd GS | 2.577 | 2.419 | 1.220 | 15.0 / 8.2 | 106.5 | 7 / 18 / 18 | 219 / 395 / 395 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.619 | 2.429 | 1.073 | 25.0 / 12.5 | 106.2 | 6 / 13 / 13 | 262 / 444 / 444 | 0 |
| AMG RS θ=0.5 | 2.706 | 2.499 | 1.177 | 25.3 / 12.6 | 106.6 | 6 / 17 / 16 | 264 / 553 / 540 | 0 |
| AMG RS θ=0.25 2× sym GS | 2.788 | 2.545 | 1.037 | 45.4 / 21.3 | 104.8 | 5 / 13 / 13 | 337 / 708 / 708 | 0 |
| AMG SA ε=0.0 W-cycle | 2.858 | 2.719 | 1.543 | 15.8 / 10.3 | 79.3 | 6 / 44 / 166 | 180 / 812 / 2884 | 0 |
| AMG SA ε=0.0 fwd/bwd GS | 2.900 | 2.707 | 1.796 | 9.7 / 5.2 | 77.6 | 11 / 84 / 255 | 195 / 981 / 2803 | 1 |
| AMG-PCG (smoothed aggregation) | 3.013 | 2.748 | 1.691 | 17.4 / 7.9 | 79.4 | 9 / 67 / 204 | 245 / 1311 / 3837 | 0 |
| AMG SA ε=0.0 2× sym GS | 3.152 | 2.845 | 1.607 | 30.9 / 13.2 | 78.2 | 8 / 56 / 173 | 333 / 1879 / 5593 | 0 |
| AMG SA ε=0.25 fwd/bwd GS | 3.333 | 3.832 | 2.125 | 13.9 / 48.5 | 79.5 | 9 / 187 / 450 | 213 / 2857 / 6763 | 5 |
| AMG SA ε=0.25 | 3.362 | 3.726 | 1.995 | 20.4 / 50.8 | 80.5 | 6 / 146 / 334 | 209 / 3221 / 7241 | 0 |
| Jacobi-PCG | 3.461 | 3.516 | 3.436 | 0.1 / 0.2 | 0.0 | 382 / 3190 / 6084 | 404 / 3380 / 6448 | 128 |
| SGS-PCG | 3.652 | 3.425 | 2.947 | 4.1 / 2.0 | 0.0 | 146 / 1065 / 3214 | 742 / 5396 / 16291 | 90 |

# Test-split work, channels N = 64 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| channels256-amgv2pilot-precond-ours-sonnet-struct-r3 | 2.338 | 2.230 | 1.089 | 10.3 / 6.4 | 78.8 | 10 / 13 / 14 | 192 / 225 / 237 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r1 | 2.349 | 2.241 | 1.089 | 10.4 / 6.4 | 83.3 | 10 / 13 / 14 | 197 / 231 / 243 | 0 |
| pilot-amgv2-channels256-precond-ours-sonnet-explore | 2.360 | 2.230 | 1.089 | 11.2 / 6.4 | 78.6 | 10 / 13 / 14 | 201 / 237 / 250 | 0 |
| tuned starting program (channels256-amgv2pilot-precond-ours-sonnet-struct-r1) | 2.365 | 2.237 | 1.089 | 11.2 / 6.4 | 81.7 | 10 / 13 / 14 | 203 / 240 / 252 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r3 | 2.373 | 2.244 | 1.093 | 11.3 / 6.4 | 83.6 | 10 / 13 / 15 | 206 / 243 / 268 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r2 | 2.385 | 2.259 | 1.109 | 11.1 / 6.4 | 86.1 | 10 / 14 / 15 | 207 / 250 / 268 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r1 | 2.400 | 2.351 | 1.351 | 6.2 / 5.1 | 84.0 | 11 / 26 / 29 | 163 / 272 / 293 | 0 |
| AMG SA ε=0.08 fwd/bwd GS | 2.400 | 2.302 | 1.112 | 9.7 / 5.8 | 112.6 | 10 / 14 / 15 | 219 / 256 / 272 | 0 |
| tuned starting program (channels256-amgv2-precond-ours-sonnet-struct-r1) | 2.413 | 2.280 | 1.105 | 11.3 / 6.0 | 101.2 | 10 / 13 / 15 | 224 / 261 / 286 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=100 | 2.417 | 2.317 | 1.109 | 9.8 / 5.7 | 121.4 | 10 / 14 / 15 | 230 / 268 / 284 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r2 | 2.435 | 2.327 | 1.089 | 11.3 / 6.4 | 121.1 | 10 / 13 / 14 | 244 / 281 / 293 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=300 | 2.454 | 2.357 | 1.097 | 10.5 / 6.0 | 139.6 | 10 / 13 / 14 | 255 / 289 / 301 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=500 | 2.454 | 2.361 | 1.097 | 10.4 / 6.0 | 141.5 | 10 / 13 / 14 | 255 / 290 / 301 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=700 | 2.456 | 2.362 | 1.097 | 10.4 / 6.0 | 142.3 | 10 / 13 / 14 | 256 / 291 / 302 | 0 |
| AMG RS θ=0.25 fwd/bwd GS | 2.467 | 2.344 | 1.087 | 13.9 / 8.1 | 108.7 | 7 / 13 / 14 | 213 / 303 / 318 | 0 |
| AMG SA ε=0.08 | 2.479 | 2.341 | 1.016 | 16.6 / 8.7 | 117.7 | 8 / 11 / 12 | 250 / 311 / 329 | 0 |
| AMG SA ε=0.08 W-cycle | 2.516 | 2.406 | 0.931 | 22.5 / 13.8 | 127.2 | 6 / 9 / 10 | 268 / 339 / 362 | 0 |
| AMG SA ε=0.0 fwd/bwd GS | 2.523 | 2.351 | 1.364 | 9.9 / 5.2 | 73.5 | 10 / 26 / 46 | 183 / 363 / 570 | 0 |
| AMG RS θ=0.5 fwd/bwd GS | 2.530 | 2.400 | 1.168 | 14.0 / 8.1 | 113.7 | 7 / 15 / 17 | 219 / 339 / 369 | 0 |
| AMG SA ε=0.0 W-cycle | 2.566 | 2.383 | 1.146 | 19.2 / 10.2 | 76.7 | 6 / 16 / 28 | 198 / 400 / 652 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.568 | 2.406 | 1.021 | 23.4 / 12.4 | 112.1 | 6 / 12 / 12 | 258 / 392 / 405 | 0 |
| AMG RS θ=0.25 W-cycle | 2.574 | 2.446 | 0.814 | 38.8 / 24.0 | 115.6 | 5 / 7 / 7 | 314 / 394 / 394 | 0 |
| AMG-PCG (smoothed aggregation) | 2.600 | 2.397 | 1.258 | 16.0 / 7.9 | 80.3 | 8 / 20 / 36 | 216 / 429 / 693 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=1000 | 2.624 | 2.768 | 1.047 | 15.1 / 30.0 | 240.7 | 9 / 11 / 13 | 385 / 417 / 450 | 0 |
| AMG RS θ=0.5 | 2.634 | 2.461 | 1.110 | 23.5 / 12.5 | 111.1 | 6 / 14 / 15 | 258 / 454 / 478 | 0 |
| AMG SA ε=0.25 fwd/bwd GS | 2.654 | 2.723 | 1.437 | 12.1 / 14.9 | 85.9 | 9 / 28 / 40 | 204 / 458 / 602 | 0 |
| AMG SA ε=0.25 | 2.668 | 2.675 | 1.320 | 16.8 / 17.2 | 84.5 | 6 / 22 / 30 | 191 / 468 / 628 | 0 |
| AMG RS θ=0.25 2× sym GS | 2.710 | 2.502 | 0.965 | 42.2 / 21.1 | 111.4 | 5 / 10 / 11 | 327 / 543 / 586 | 0 |
| AMG SA ε=0.0 2× sym GS | 2.727 | 2.472 | 1.170 | 29.2 / 13.2 | 78.1 | 7 / 18 / 31 | 290 / 607 / 1014 | 0 |
| SGS-PCG | 2.945 | 2.721 | 2.244 | 4.0 / 2.0 | 0.0 | 76 / 184 / 310 | 382 / 927 / 1561 | 2 |
| Jacobi-PCG | 2.978 | 3.041 | 2.961 | 0.0 / 0.2 | 0.0 | 194 / 504 / 2636 | 202 / 524 / 2742 | 65 |

# Test-split work, channels N = 256 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| AMG SA ε=0.08 fwd/bwd GS | 2.441 | 2.322 | 1.189 | 9.8 / 5.5 | 108.2 | 12 / 16 / 18 | 238 / 281 / 302 | 0 |
| AMG SA ε=0.08 W-cycle | 2.494 | 2.369 | 0.936 | 21.6 / 12.6 | 116.2 | 7 / 9 / 9 | 274 / 320 / 320 | 0 |
| AMG RS θ=0.25 fwd/bwd GS | 2.509 | 2.433 | 1.194 | 11.5 / 8.2 | 125.2 | 8 / 17 / 19 | 225 / 337 / 362 | 0 |
| AMG SA ε=0.08 | 2.531 | 2.360 | 1.117 | 16.8 / 8.4 | 105.7 | 10 / 14 / 15 | 284 / 355 / 373 | 0 |
| pilot-amg-channels128-precond-ours-sonnet | 2.607 | 2.432 | 1.503 | 9.5 / 5.3 | 60.9 | 12 / 37 / 76 | 186 / 448 / 861 | 0 |
| AMG RS θ=0.25 W-cycle | 2.617 | 2.475 | 0.800 | 44.0 / 25.8 | 129.0 | 5 / 6 / 7 | 354 / 399 / 444 | 0 |
| AMG SA ε=0.0 W-cycle | 2.636 | 2.440 | 1.198 | 20.3 / 10.4 | 87.4 | 7 / 18 / 28 | 236 / 470 / 694 | 0 |
| AMG RS θ=0.5 fwd/bwd GS | 2.645 | 2.501 | 1.316 | 14.2 / 8.2 | 121.7 | 9 / 20 / 24 | 258 / 433 / 486 | 0 |
| AMG SA ε=0.0 fwd/bwd GS | 2.653 | 2.478 | 1.533 | 9.6 / 5.2 | 79.3 | 14 / 40 / 64 | 227 / 507 / 750 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.660 | 2.467 | 1.133 | 24.6 / 12.6 | 106.0 | 7 / 15 / 16 | 285 / 490 / 516 | 0 |
| AMG-PCG (smoothed aggregation) | 2.703 | 2.509 | 1.426 | 14.7 / 7.9 | 76.4 | 11 / 32 / 50 | 249 / 571 / 862 | 0 |
| tuned starting program (pilot-amg-channels128-precond-ours-sonnet) | 2.752 | 2.494 | 1.438 | 17.1 / 7.9 | 56.4 | 9 / 32 / 65 | 219 / 645 / 1234 | 0 |
| AMG RS θ=0.5 | 2.786 | 2.582 | 1.269 | 24.9 / 12.6 | 123.5 | 8 / 19 / 22 | 331 / 615 / 680 | 0 |
| AMG RS θ=0.25 2× sym GS | 2.834 | 2.606 | 1.082 | 44.4 / 21.4 | 129.3 | 6 / 13 / 15 | 402 / 720 / 811 | 0 |
| AMG SA ε=0.0 2× sym GS | 2.891 | 2.610 | 1.335 | 30.4 / 13.3 | 89.1 | 9 / 25 / 40 | 371 / 873 / 1343 | 0 |
| Jacobi-PCG | 3.436 | 3.495 | 3.415 | 0.0 / 0.2 | 0.0 | 947 / 4236 / 2719 | 994 / 4446 / 2853 | 144 |
| AMG SA ε=0.25 | 3.500 | 4.338 | 2.063 | 24.5 / 185.2 | 88.1 | 6 / 161 / 268 | 241 / 4199 / 6943 | 0 |
| AMG SA ε=0.25 fwd/bwd GS | 3.513 | 4.469 | 2.201 | 18.2 / 182.9 | 91.9 | 9 / 218 / 372 | 264 / 4268 / 7228 | 2 |
| SGS-PCG | 3.859 | 3.645 | 3.168 | 3.9 / 2.0 | 0.0 | 271 / 1945 / 5972 | 1330 / 9545 / 29309 | 104 |

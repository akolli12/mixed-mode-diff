# Test-split work, channels N = 256 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all on one machine. Cost per iteration timed against matvec!; counted score uses the counted cost (passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.

| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|---|
| channels256-amgv2-precond-ours-sonnet-struct-r1 | 2.296 | 2.233 | 1.179 | 6.1 / 4.4 | 89.8 | 13 / 15 / 18 | 182 / 196 / 214 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r3 | 2.317 | 2.180 | 1.106 | 10.2 / 5.8 | 65.1 | 11 / 13 / 15 | 188 / 210 / 232 | 0 |
| tuned starting program (channels256-amgv2pilot-precond-ours-sonnet-struct-r1) | 2.324 | 2.155 | 1.106 | 11.1 / 5.8 | 56.6 | 11 / 13 / 15 | 189 / 214 / 238 | 0 |
| pilot-amgv2-channels256-precond-ours-sonnet-explore | 2.340 | 2.180 | 1.106 | 11.0 / 5.8 | 65.0 | 11 / 13 / 15 | 197 / 221 / 245 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r1 | 2.364 | 2.243 | 1.106 | 10.1 / 5.8 | 88.7 | 11 / 13 / 15 | 211 / 233 / 256 | 0 |
| channels256-amgv2pilot-precond-ours-sonnet-struct-r2 | 2.365 | 2.214 | 1.106 | 11.1 / 5.8 | 77.1 | 11 / 13 / 15 | 210 / 234 / 258 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r3 | 2.404 | 2.262 | 1.121 | 11.1 / 5.8 | 93.3 | 11 / 14 / 15 | 226 / 262 / 274 | 0 |
| channels256-amgv2-precond-ours-sonnet-struct-r2 | 2.409 | 2.262 | 1.130 | 11.1 / 5.6 | 93.0 | 11 / 14 / 16 | 226 / 262 / 286 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=700 | 2.422 | 2.305 | 1.157 | 9.9 / 5.6 | 106.5 | 12 / 15 / 17 | 238 / 270 / 292 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=100 | 2.423 | 2.299 | 1.182 | 9.9 / 5.5 | 99.0 | 12 / 16 / 18 | 229 / 273 / 295 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=500 | 2.428 | 2.311 | 1.157 | 10.0 / 5.6 | 109.6 | 12 / 15 / 17 | 241 / 274 / 296 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=300 | 2.428 | 2.310 | 1.165 | 10.0 / 5.6 | 107.0 | 12 / 15 / 17 | 238 / 271 / 293 | 0 |
| tuned starting program (channels256-amgv2-precond-ours-sonnet-struct-r1) | 2.432 | 2.290 | 1.137 | 11.1 / 5.7 | 103.4 | 11 / 14 / 16 | 237 / 273 / 298 | 0 |
| AMG SA ε=0.08 fwd/bwd GS, max_coarse=1000 | 2.434 | 2.320 | 1.157 | 10.0 / 5.6 | 113.7 | 12 / 15 / 17 | 245 / 278 / 300 | 0 |
| AMG SA ε=0.08 fwd/bwd GS | 2.448 | 2.330 | 1.189 | 9.8 / 5.5 | 112.2 | 12 / 16 / 18 | 242 / 285 / 307 | 0 |
| AMG SA ε=0.08 W-cycle | 2.491 | 2.369 | 0.936 | 21.4 / 12.6 | 115.7 | 7 / 9 / 9 | 272 / 317 / 317 | 0 |
| AMG SA ε=0.08 | 2.539 | 2.371 | 1.117 | 16.8 / 8.4 | 111.7 | 10 / 14 / 15 | 290 / 362 / 379 | 0 |
| AMG RS θ=0.25 fwd/bwd GS | 2.568 | 2.429 | 1.194 | 14.7 / 8.2 | 122.3 | 8 / 17 / 19 | 248 / 389 / 420 | 0 |
| AMG RS θ=0.25 W-cycle | 2.611 | 2.470 | 0.800 | 43.7 / 25.8 | 125.7 | 5 / 6 / 7 | 349 / 394 / 439 | 0 |
| AMG SA ε=0.0 W-cycle | 2.639 | 2.447 | 1.198 | 20.1 / 10.4 | 91.5 | 7 / 18 / 28 | 239 / 472 / 694 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.651 | 2.450 | 1.133 | 24.7 / 12.6 | 95.0 | 7 / 15 / 16 | 275 / 481 / 507 | 0 |
| AMG RS θ=0.5 fwd/bwd GS | 2.655 | 2.500 | 1.316 | 14.7 / 8.2 | 120.9 | 9 / 20 / 24 | 262 / 443 / 498 | 0 |
| AMG SA ε=0.0 fwd/bwd GS | 2.660 | 2.488 | 1.533 | 9.6 / 5.2 | 86.1 | 14 / 40 / 64 | 234 / 514 / 757 | 0 |
| AMG-PCG (smoothed aggregation) | 2.742 | 2.506 | 1.426 | 16.6 / 7.9 | 74.4 | 11 / 32 / 50 | 268 / 628 / 953 | 0 |
| AMG RS θ=0.5 | 2.782 | 2.583 | 1.269 | 24.5 / 12.6 | 124.0 | 8 / 19 / 22 | 328 / 609 / 673 | 0 |
| AMG RS θ=0.25 2× sym GS | 2.832 | 2.600 | 1.082 | 44.6 / 21.4 | 124.3 | 6 / 13 / 15 | 398 / 717 / 809 | 0 |
| AMG SA ε=0.0 2× sym GS | 2.892 | 2.608 | 1.335 | 30.5 / 13.3 | 86.9 | 9 / 25 / 40 | 371 / 875 / 1348 | 0 |
| Jacobi-PCG | 3.441 | 3.495 | 3.415 | 0.1 / 0.2 | 0.0 | 947 / 4236 / 2719 | 1004 / 4491 / 2882 | 144 |
| AMG SA ε=0.25 | 3.499 | 4.338 | 2.063 | 24.5 / 185.2 | 88.0 | 6 / 161 / 268 | 241 / 4189 / 6928 | 0 |
| AMG SA ε=0.25 fwd/bwd GS | 3.548 | 4.469 | 2.201 | 19.9 / 182.9 | 89.6 | 9 / 218 / 372 | 278 / 4653 / 7887 | 2 |
| SGS-PCG | 3.860 | 3.645 | 3.168 | 3.9 / 2.0 | 0.0 | 271 / 1945 / 5972 | 1333 / 9566 / 29374 | 104 |

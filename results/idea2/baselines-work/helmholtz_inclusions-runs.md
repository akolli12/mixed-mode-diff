# Helmholtz inclusions, test split (8 instances per frequency)

Score = mean log10 work in matvec equivalents (lower is better), restarted flexible GMRES(30) to 1e-8, work = prepare + setup + iterations × (1 + cost) + orthogonalisation; all on one machine.

| Method | Score | Cost per iteration | Prepare + setup (largest grid) | Median iterations (2 / 4 / 8 / 16 / 32) | Median work (2 / 4 / 8 / 16 / 32) | Unconverged |
|---|---|---|---|---|---|---|
| direct solve: sparse LU of A itself (1 iteration) | 2.523 | 9.9 | 671 | 1 / 1 / 1 / 1 / 1 | 237 / 215 / 260 / 454 / 682 | 0 |
| exact shifted Laplacian (β = 0.5, sparse LU) | 3.180 | 9.8 | 764 | 16 / 27 / 60 / 140 / 376 | 485 / 696 / 1362 / 2797 / 7166 | 0 |
| helmholtz-inclusions-ours-sonnet-r1 | 3.287 | 32.3 | 131 | 12 / 19 / 35 / 92 / 294 | 603 / 787 / 1434 / 3668 / 11708 | 0 |
| helmholtz-inclusions-score_only-sonnet-r1 | 3.352 | 16.1 | 143 | 16 / 34 / 73 / 192 / 676 | 535 / 867 / 1760 / 4495 / 15864 | 2 |
| helmholtz-inclusions-llm_only-sonnet-r1 | 3.380 | 15.7 | 149 | 21 / 44 / 82 / 192 / 636 | 652 / 1048 / 1941 / 4469 / 14670 | 1 |
| helmholtz-inclusions-seed-tuned | 3.401 | 27.0 | 151 | 16 / 28 / 58 / 140 / 438 | 687 / 1048 / 2073 / 4862 / 15085 | 0 |
| shifted-Laplacian multigrid, textbook θ (seed at THETA0) | 3.667 | 26.8 | 168 | 24 / 53 / 118 / 292 / 905 | 947 / 1987 / 4082 / 10001 / 30939 | 3 |
| no preconditioner | 4.903 | 0.1 | 0 | 3771 / 8103 / 17683 / 17697 / 15477 | 27877 / 59574 / 129454 / 129193 / 112755 | 40 |

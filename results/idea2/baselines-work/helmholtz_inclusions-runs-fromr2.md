# Helmholtz inclusions, test split (8 instances per frequency)

Score = mean log10 work in matvec equivalents (lower is better), restarted flexible GMRES(30) to 1e-8, work = prepare + setup + iterations × (1 + cost) + orthogonalisation; all on one machine.

| Method | Score | Cost per iteration | Prepare + setup (largest grid) | Median iterations (2 / 4 / 8 / 16 / 32) | Median work (2 / 4 / 8 / 16 / 32) | Unconverged |
|---|---|---|---|---|---|---|
| direct solve: sparse LU of A itself (1 iteration) | 2.539 | 10.1 | 712 | 1 / 1 / 1 / 1 / 1 | 269 / 258 / 313 / 316 / 724 | 0 |
| exact shifted Laplacian (β = 0.5, sparse LU) | 3.189 | 10.0 | 609 | 16 / 27 / 60 / 140 / 376 | 509 / 710 / 1402 / 2850 / 7052 | 0 |
| helmholtz-inclusions-ours-sonnet-fromr2-r1 | 3.216 | 22.1 | 188 | 13 / 19 / 33 / 92 / 488 | 514 / 619 / 1033 / 2821 / 14481 | 0 |
| helmholtz-inclusions-score_only-sonnet-fromr2-r1 | 3.220 | 21.1 | 150 | 13 / 18 / 34 / 106 / 466 | 601 / 554 / 1031 / 3062 / 13323 | 0 |
| helmholtz-inclusions-llm_only-sonnet-fromr2-r1 | 3.246 | 21.1 | 136 | 14 / 22 / 42 / 112 / 404 | 524 / 682 / 1274 / 3205 / 11567 | 0 |
| helmholtz-inclusions-ours-sonnet-r2 | 3.249 | 21.3 | 141 | 14 / 22 / 42 / 112 / 405 | 537 / 682 / 1250 / 3256 / 11666 | 0 |
| helmholtz-inclusions-seed-tuned | 3.414 | 26.7 | 173 | 16 / 28 / 58 / 140 / 438 | 796 / 1053 / 2072 / 4878 / 14961 | 0 |
| shifted-Laplacian multigrid, textbook θ (seed at THETA0) | 3.665 | 27.0 | 154 | 24 / 53 / 118 / 292 / 905 | 971 / 1893 / 4087 / 10055 / 31053 | 3 |
| no preconditioner | 4.903 | 0.1 | 0 | 3771 / 8103 / 17683 / 17697 / 15477 | 27898 / 59620 / 129553 / 129292 / 112841 | 40 |

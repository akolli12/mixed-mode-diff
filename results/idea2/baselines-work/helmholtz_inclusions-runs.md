# Helmholtz inclusions, test split (8 instances per frequency)

Score = mean log10 work in matvec equivalents (lower is better), restarted flexible GMRES(30) to 1e-8, work = prepare + setup + iterations × (1 + cost) + orthogonalisation; all on one machine.

| Method | Score | Cost per iteration | Prepare + setup (largest grid) | Median iterations (2 / 4 / 8 / 16 / 32) | Median work (2 / 4 / 8 / 16 / 32) | Unconverged |
|---|---|---|---|---|---|---|
| direct solve: sparse LU of A itself (1 iteration) | 2.536 | 10.3 | 589 | 1 / 1 / 1 / 1 / 1 | 227 / 245 / 317 / 452 / 601 | 0 |
| exact shifted Laplacian (β = 0.5, sparse LU) | 3.179 | 9.9 | 753 | 16 / 27 / 60 / 140 / 376 | 489 / 690 / 1341 / 2828 / 7174 | 0 |
| helmholtz-inclusions-ours-sonnet-r2 | 3.235 | 20.6 | 101 | 14 / 22 / 42 / 112 / 405 | 509 / 652 / 1215 / 3216 / 11375 | 0 |
| helmholtz-inclusions-score_only-sonnet-r3 | 3.288 | 19.8 | 115 | 18 / 26 / 50 / 120 / 440 | 659 / 785 / 1439 / 3300 / 11996 | 0 |
| helmholtz-inclusions-ours-sonnet-r3 | 3.303 | 23.4 | 94 | 18 / 26 / 50 / 117 / 340 | 672 / 881 / 1615 / 3663 / 10445 | 0 |
| helmholtz-inclusions-ours-sonnet-r1 | 3.312 | 34.2 | 128 | 12 / 19 / 35 / 92 / 294 | 626 / 846 / 1543 / 3867 / 12265 | 0 |
| helmholtz-inclusions-score_only-sonnet-r2 | 3.332 | 15.6 | 117 | 18 / 34 / 67 / 170 / 578 | 611 / 867 / 1601 / 3983 / 13280 | 1 |
| helmholtz-inclusions-llm_only-sonnet-r3 | 3.368 | 15.8 | 110 | 21 / 44 / 81 / 191 / 628 | 603 / 1039 / 1884 / 4417 / 14489 | 1 |
| helmholtz-inclusions-llm_only-sonnet-r1 | 3.372 | 15.6 | 129 | 21 / 44 / 82 / 192 / 636 | 613 / 1031 / 1924 / 4446 / 14586 | 1 |
| helmholtz-inclusions-score_only-sonnet-r1 | 3.386 | 15.8 | 90 | 16 / 34 / 73 / 192 / 676 | 502 / 1413 / 1706 / 4495 / 15647 | 2 |
| helmholtz-inclusions-seed-tuned | 3.393 | 26.6 | 131 | 16 / 28 / 58 / 140 / 438 | 653 / 1025 / 2058 / 4839 / 14895 | 0 |
| helmholtz-inclusions-llm_only-sonnet-r2 | 3.464 | 16.5 | 131 | 19 / 44 / 106 / 268 / 902 | 582 / 1090 / 2571 / 6435 / 21465 | 3 |
| shifted-Laplacian multigrid, textbook θ (seed at THETA0) | 3.661 | 26.6 | 167 | 24 / 53 / 118 / 292 / 905 | 946 / 1876 / 4067 / 9974 / 30745 | 3 |
| no preconditioner | 4.903 | 0.1 | 0 | 3771 / 8103 / 17683 / 17697 / 15477 | 27886 / 59593 / 129495 / 129234 / 112791 | 40 |

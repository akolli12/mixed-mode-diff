# Helmholtz inclusions, test split (8 instances per frequency)

Score = mean log10 work in matvec equivalents (lower is better), restarted flexible GMRES(30) to 1e-8, work = prepare + setup + iterations × (1 + cost) + orthogonalisation; all on one machine.

| Method | Score | Cost per iteration | Prepare + setup (largest grid) | Median iterations (2 / 4 / 8 / 16 / 32) | Median work (2 / 4 / 8 / 16 / 32) | Unconverged |
|---|---|---|---|---|---|---|
| direct solve: sparse LU of A itself (1 iteration) | 2.574 | 10.7 | 737 | 1 / 1 / 1 / 1 / 1 | 292 / 265 / 333 / 381 / 750 | 0 |
| exact shifted Laplacian (β = 0.5, sparse LU) | 3.180 | 9.8 | 882 | 16 / 27 / 60 / 140 / 376 | 511 / 685 / 1303 / 2791 / 7268 | 0 |
| helmholtz-inclusions-seed-tuned | 3.414 | 28.2 | 74 | 16 / 28 / 58 / 140 / 438 | 701 / 1084 / 2142 / 5023 / 15510 | 0 |
| shifted-Laplacian multigrid, textbook θ (seed at THETA0) | 3.680 | 27.4 | 176 | 24 / 53 / 118 / 292 / 905 | 988 / 2017 / 4258 / 10300 / 31491 | 3 |
| no preconditioner | 4.903 | 0.1 | 0 | 3771 / 8103 / 17683 / 17697 / 15477 | 27896 / 59615 / 129542 / 129281 / 112832 | 40 |

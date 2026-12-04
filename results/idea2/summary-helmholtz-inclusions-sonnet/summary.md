# Idea 2 summary (9 runs)

## helmholtz_inclusions, N = 64, frame `precond`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| helmholtz-inclusions-ours-sonnet-r1 | ours | 3.399 | 3.359 | 1.660 | 34.1 | 99 | 0 | 6 | test.json |
| helmholtz-inclusions-ours-sonnet-r2 | ours | 3.398 | 3.240 | 1.755 | 21.7 | 142 | 0 | 1 | test.json |
| helmholtz-inclusions-ours-sonnet-r3 | ours | 3.455 | 3.302 | 1.786 | 24.7 | 81 | 0 | 3 | test.json |
| helmholtz-inclusions-score_only-sonnet-r1 | score_only | 3.398 | 3.337 | 1.941 | 16.3 | 101 | 2 | 5 | test.json |
| helmholtz-inclusions-score_only-sonnet-r2 | score_only | 3.399 | 3.307 | 1.921 | 16.2 | 149 | 1 | 4 | test.json |
| helmholtz-inclusions-score_only-sonnet-r3 | score_only | 3.377 | 3.265 | 1.809 | 20.5 | 85 | 0 | 2 | test.json |
| helmholtz-inclusions-llm_only-sonnet-r1 | llm_only | 3.663 | 3.366 | 1.982 | 16.4 | 118 | 1 | 8 | test.json |
| helmholtz-inclusions-llm_only-sonnet-r2 | llm_only | 3.658 | 3.448 | 2.059 | 16.6 | 135 | 3 | 9 | test.json |
| helmholtz-inclusions-llm_only-sonnet-r3 | llm_only | 3.658 | 3.363 | 1.980 | 16.4 | 110 | 1 | 7 | test.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 3 | 3.300 | 0.060 | 3.417 | 1, 3, 6 |
| score_only | 3 | 3.303 | 0.036 | 3.391 | 2, 4, 5 |
| llm_only | 3 | 3.392 | 0.048 | 3.659 | 7, 8, 9 |

Exact permutation tests (two-sided, difference of mean best scores):

- ours vs score_only: difference -0.002, p = 0.90
- ours vs llm_only: difference -0.092, p = 0.10
- score_only vs llm_only: difference -0.090, p = 0.10

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 |
|---|---|---|---|---|
| ours | 3.213 | 3.141 | 3.093 | 3.075 |
| score_only | 3.208 | 3.144 | 3.113 | 3.106 |
| llm_only | 3.489 | 3.209 | 3.206 | 3.204 |

### Reliability (candidates by outcome)

| Mode | ok |
|---|---|
| ours | 45 |
| score_only | 45 |
| llm_only | 45 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | 1/1 (100%) | 2/6 (33%) |
| stuck at a bound → parameter gone | 0/1 (0%) | 0/6 (0%) |
| no effect → parameter gone | – | – |
| unflagged → parameter gone (control) | 0/295 (0%) | 5/366 (1%) |
| unflagged, kept → a bound widened (control) | 53/295 (18%) | 19/361 (5%) |
| replies using the report's terms | 26/45 (58%) | 1/45 (2%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 45 | 404k | 264k | $3.45 |
| score_only | 45 | 384k | 265k | $3.42 |
| llm_only | 45 | 369k | 267k | $3.41 |

Plots: `test-by-contrast-helmholtz_inclusions-64-precond.png`, `search-helmholtz_inclusions-64-precond.png`

# Idea 2 summary (9 runs)

## channels, N = 64, frame `precond`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| channels64-precond-ours-r1 | ours | 3.277 | 3.303 | 1.445 | 7.9 | 1780 | 0 | 8 | test_rescored.json |
| channels64-precond-ours-r2 | ours | 3.283 | 2.535 | 1.697 | 6.0 | 40 | 0 | 1 | test_rescored.json |
| channels64-precond-ours-r3 | ours | 3.284 | 2.895 | 1.462 | 8.6 | 502 | 0 | 6 | test_rescored.json |
| channels64-precond-score_only-r1 | score_only | 3.291 | 3.612 | 0.881 | 34.3 | 3828 | 0 | 9 | test_rescored.json |
| channels64-precond-score_only-r2 | score_only | 3.285 | 2.684 | 1.623 | 9.3 | 88 | 0 | 3 | test_rescored.json |
| channels64-precond-score_only-r3 | score_only | 3.291 | 2.921 | 1.406 | 14.8 | 445 | 0 | 7 | test_rescored.json |
| channels64-precond-llm_only-r1 | llm_only | 3.535 | 2.697 | 1.948 | 5.1 | 38 | 0 | 4 | test_rescored.json |
| channels64-precond-llm_only-r2 | llm_only | 3.531 | 2.844 | 1.459 | 10.0 | 405 | 0 | 5 | test_rescored.json |
| channels64-precond-llm_only-r3 | llm_only | 3.524 | 2.563 | 1.856 | 5.0 | 9 | 0 | 2 | test_rescored.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 3 | 2.911 | 0.385 | 3.282 | 1, 6, 8 |
| score_only | 3 | 3.072 | 0.482 | 3.289 | 3, 7, 9 |
| llm_only | 3 | 2.701 | 0.141 | 3.530 | 2, 4, 5 |

Exact permutation tests (two-sided, difference of mean best scores):

- ours vs score_only: difference -0.161, p = 0.60
- ours vs llm_only: difference +0.210, p = 0.50
- score_only vs llm_only: difference +0.371, p = 0.30

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 | after 20 |
|---|---|---|---|---|---|
| ours | 3.129 | 2.599 | 2.524 | 2.346 | 2.346 |
| score_only | 3.130 | 2.817 | 2.675 | 2.550 | 2.492 |
| llm_only | 3.462 | 2.933 | 2.732 | 2.718 | 2.528 |

### Reliability (candidates by outcome)

| Mode | ok | cost check | prepare | asking the model | tuning | loading the code | running |
|---|---|---|---|---|---|---|---|
| ours | 36 | 8 | 6 | 9 | 1 | 0 | 0 |
| score_only | 39 | 9 | 1 | 4 | 3 | 2 | 2 |
| llm_only | 36 | 12 | 11 | 0 | 0 | 1 | 0 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | – | 0/3 (0%) |
| stuck at a bound → parameter gone | – | 2/3 (67%) |
| no effect → parameter gone | 5/12 (42%) | 20/48 (42%) |
| unflagged → parameter gone (control) | 77/171 (45%) | 145/332 (44%) |
| unflagged, kept → a bound widened (control) | 11/94 (12%) | 25/187 (13%) |
| replies using the report's terms | 9/51 (18%) | 0/56 (0%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 51 | 164k | 437k | $1.90 |
| score_only | 56 | 182k | 378k | $1.68 |
| llm_only | 60 | 202k | 382k | $1.72 |

Plots: `test-by-contrast-channels-64-precond.png`, `search-channels-64-precond.png`

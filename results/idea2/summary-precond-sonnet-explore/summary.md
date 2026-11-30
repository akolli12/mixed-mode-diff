# Idea 2 summary (15 runs)

## channels, N = 64, frame `precond`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| channels64-precond-ours-sonnet-explore-r1 | ours | 3.288 | 2.435 | 1.527 | 5.7 | 73 | 0 | 9 | test.json |
| channels64-precond-ours-sonnet-explore-r2 | ours | 3.313 | 2.453 | 1.580 | 6.1 | 46 | 0 | 11 | test.json |
| channels64-precond-ours-sonnet-explore-r3 | ours | 3.301 | 2.466 | 1.584 | 6.0 | 57 | 0 | 13 | test.json |
| channels64-precond-ours-sonnet-explore-r4 | ours | 3.316 | 2.435 | 1.577 | 6.1 | 39 | 0 | 10 | test.json |
| channels64-precond-ours-sonnet-explore-r5 | ours | 3.289 | 2.379 | 1.544 | 4.6 | 75 | 0 | 2 | test.json |
| channels64-precond-score_only-sonnet-explore-r1 | score_only | 3.284 | 2.382 | 1.544 | 6.2 | 23 | 0 | 4 | test.json |
| channels64-precond-score_only-sonnet-explore-r2 | score_only | 3.287 | 2.404 | 1.579 | 5.8 | 31 | 0 | 6 | test.json |
| channels64-precond-score_only-sonnet-explore-r3 | score_only | 3.278 | 2.368 | 1.543 | 5.8 | 29 | 0 | 1 | test.json |
| channels64-precond-score_only-sonnet-explore-r4 | score_only | 3.291 | 2.518 | 1.841 | 4.4 | 19 | 5 | 14 | test.json |
| channels64-precond-score_only-sonnet-explore-r5 | score_only | 3.291 | 2.555 | 1.744 | 4.7 | 80 | 7 | 15 | test.json |
| channels64-precond-llm_only-sonnet-explore-r1 | llm_only | 3.545 | 2.389 | 1.547 | 5.0 | 67 | 0 | 5 | test.json |
| channels64-precond-llm_only-sonnet-explore-r2 | llm_only | 3.536 | 2.459 | 1.611 | 6.2 | 32 | 0 | 12 | test.json |
| channels64-precond-llm_only-sonnet-explore-r3 | llm_only | 3.525 | 2.381 | 1.617 | 4.6 | 52 | 0 | 3 | test.json |
| channels64-precond-llm_only-sonnet-explore-r4 | llm_only | 3.549 | 2.411 | 1.507 | 6.6 | 43 | 0 | 7 | test.json |
| channels64-precond-llm_only-sonnet-explore-r5 | llm_only | 3.532 | 2.424 | 1.752 | 4.3 | 18 | 0 | 8 | test.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 5 | 2.434 | 0.033 | 3.301 | 2, 9, 10, 11, 13 |
| score_only | 5 | 2.445 | 0.085 | 3.286 | 1, 4, 6, 14, 15 |
| llm_only | 5 | 2.413 | 0.031 | 3.537 | 3, 5, 7, 8, 12 |

Exact permutation tests (two-sided, difference of mean best scores):

- ours vs score_only: difference -0.012, p = 0.76
- ours vs llm_only: difference +0.021, p = 0.32
- score_only vs llm_only: difference +0.033, p = 0.44

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 | after 20 |
|---|---|---|---|---|---|
| ours | 3.119 | 2.378 | 2.357 | 2.350 | 2.337 |
| score_only | 3.128 | 2.381 | 2.373 | 2.373 | 2.357 |
| llm_only | 3.454 | 2.478 | 2.410 | 2.378 | 2.377 |

### Reliability (candidates by outcome)

| Mode | ok | prepare | loading the code |
|---|---|---|---|
| ours | 98 | 2 | 0 |
| score_only | 100 | 0 | 0 |
| llm_only | 98 | 1 | 1 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | – | – |
| stuck at a bound → parameter gone | – | – |
| no effect → parameter gone | 15/24 (62%) | – |
| unflagged → parameter gone (control) | 25/286 (9%) | 28/275 (10%) |
| unflagged, kept → a bound widened (control) | 41/261 (16%) | 33/247 (13%) |
| replies using the report's terms | 12/100 (12%) | 3/100 (3%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 100 | 364k | 183k | $2.56 |
| score_only | 100 | 342k | 203k | $2.71 |
| llm_only | 100 | 336k | 197k | $2.65 |

Plots: `test-by-contrast-channels-64-precond.png`, `search-channels-64-precond.png`

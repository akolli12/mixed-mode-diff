# Idea 2 summary (15 runs)

## channels, N = 64, frame `precond`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| channels64-precond-ours-sonnet-r1 | ours | 3.298 | 2.384 | 1.626 | 4.9 | 31 | 0 | 5 | test.json |
| channels64-precond-ours-sonnet-r2 | ours | 3.289 | 2.410 | 1.584 | 6.0 | 22 | 0 | 8 | test.json |
| channels64-precond-ours-sonnet-r3 | ours | 3.291 | 2.382 | 1.542 | 6.2 | 25 | 0 | 4 | test.json |
| channels64-precond-ours-sonnet-r4 | ours | 3.293 | 2.592 | 1.656 | 7.5 | 35 | 16 | 15 | test.json |
| channels64-precond-ours-sonnet-r5 | ours | 3.288 | 2.414 | 1.544 | 5.2 | 76 | 0 | 9 | test.json |
| channels64-precond-score_only-sonnet-r1 | score_only | 3.286 | 2.426 | 1.544 | 5.2 | 83 | 0 | 10 | test.json |
| channels64-precond-score_only-sonnet-r2 | score_only | 3.280 | 2.456 | 1.544 | 4.9 | 108 | 0 | 12 | test.json |
| channels64-precond-score_only-sonnet-r3 | score_only | 3.284 | 2.381 | 1.543 | 5.9 | 31 | 0 | 3 | test.json |
| channels64-precond-score_only-sonnet-r4 | score_only | 3.293 | 2.535 | 1.828 | 4.8 | 16 | 13 | 14 | test.json |
| channels64-precond-score_only-sonnet-r5 | score_only | 3.278 | 2.409 | 1.581 | 6.2 | 20 | 0 | 7 | test.json |
| channels64-precond-llm_only-sonnet-r1 | llm_only | 3.557 | 2.353 | 1.753 | 3.5 | 24 | 0 | 1 | test.json |
| channels64-precond-llm_only-sonnet-r2 | llm_only | 3.545 | 2.451 | 1.557 | 5.9 | 67 | 0 | 11 | test.json |
| channels64-precond-llm_only-sonnet-r3 | llm_only | 3.533 | 2.406 | 1.547 | 6.2 | 33 | 0 | 6 | test.json |
| channels64-precond-llm_only-sonnet-r4 | llm_only | 3.533 | 2.378 | 1.547 | 6.1 | 23 | 0 | 2 | test.json |
| channels64-precond-llm_only-sonnet-r5 | llm_only | 3.550 | 2.532 | 1.655 | 5.8 | 78 | 0 | 13 | test.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 5 | 2.436 | 0.088 | 3.292 | 4, 5, 8, 9, 15 |
| score_only | 5 | 2.441 | 0.059 | 3.284 | 3, 7, 10, 12, 14 |
| llm_only | 5 | 2.424 | 0.071 | 3.543 | 1, 2, 6, 11, 13 |

Exact permutation tests (two-sided, difference of mean best scores):

- ours vs score_only: difference -0.005, p = 0.90
- ours vs llm_only: difference +0.012, p = 0.78
- score_only vs llm_only: difference +0.017, p = 0.63

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 | after 20 |
|---|---|---|---|---|---|
| ours | 3.126 | 2.382 | 2.364 | 2.349 | 2.349 |
| score_only | 3.124 | 2.381 | 2.377 | 2.374 | 2.373 |
| llm_only | 3.455 | 2.424 | 2.384 | 2.379 | 2.360 |

### Reliability (candidates by outcome)

| Mode | ok | prepare | cost check |
|---|---|---|---|
| ours | 98 | 1 | 1 |
| score_only | 100 | 0 | 0 |
| llm_only | 99 | 1 | 0 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | 15/15 (100%) | – |
| stuck at a bound → parameter gone | 0/15 (0%) | – |
| no effect → parameter gone | 0/1 (0%) | – |
| unflagged → parameter gone (control) | 30/263 (11%) | 22/265 (8%) |
| unflagged, kept → a bound widened (control) | 69/233 (30%) | 43/243 (18%) |
| replies using the report's terms | 18/100 (18%) | 1/100 (1%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 100 | 333k | 166k | $2.33 |
| score_only | 100 | 307k | 179k | $2.40 |
| llm_only | 100 | 307k | 199k | $2.61 |

Plots: `test-by-contrast-channels-64-precond.png`, `search-channels-64-precond.png`

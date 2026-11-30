# Idea 2 summary (15 runs)

## channels, N = 64, frame `precond`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| channels64-precond-ours-r1 | ours | 3.291 | 2.843 | 1.774 | 5.9 | 341 | 0 | 10 | test.json |
| channels64-precond-ours-r2 | ours | 3.284 | 2.491 | 1.486 | 9.3 | 23 | 0 | 2 | test.json |
| channels64-precond-ours-r3 | ours | 3.285 | 2.587 | 1.683 | 6.4 | 63 | 4 | 4 | test.json |
| channels64-precond-ours-r4 | ours | 3.285 | 2.819 | 1.770 | 8.2 | 100 | 25 | 8 | test.json |
| channels64-precond-ours-r5 | ours | 3.268 | 2.750 | 1.576 | 13.1 | 57 | 5 | 6 | test.json |
| channels64-precond-score_only-r1 | score_only | 3.296 | 2.389 | 1.575 | 5.5 | 36 | 0 | 1 | test.json |
| channels64-precond-score_only-r2 | score_only | 3.276 | 2.844 | 1.583 | 15.2 | 71 | 17 | 11 | test.json |
| channels64-precond-score_only-r3 | score_only | 3.272 | 2.859 | 1.427 | 25.7 | 35 | 0 | 12 | test.json |
| channels64-precond-score_only-r4 | score_only | 3.296 | 3.064 | 1.830 | 9.4 | 509 | 0 | 14 | test.json |
| channels64-precond-score_only-r5 | score_only | 3.292 | 2.841 | 1.513 | 19.9 | 34 | 11 | 9 | test.json |
| channels64-precond-llm_only-r1 | llm_only | 3.528 | 2.756 | 1.902 | 5.8 | 96 | 0 | 7 | test.json |
| channels64-precond-llm_only-r2 | llm_only | 3.513 | 2.920 | 2.262 | 3.9 | 121 | 0 | 13 | test.json |
| channels64-precond-llm_only-r3 | llm_only | 3.523 | 2.619 | 1.367 | 15.9 | 45 | 0 | 5 | test.json |
| channels64-precond-llm_only-r4 | llm_only | 3.530 | 3.077 | 2.297 | 5.8 | 33 | 3 | 15 | test.json |
| channels64-precond-llm_only-r5 | llm_only | 3.550 | 2.523 | 1.246 | 17.0 | 35 | 0 | 3 | test.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 5 | 2.698 | 0.153 | 3.283 | 2, 4, 6, 8, 10 |
| score_only | 5 | 2.800 | 0.248 | 3.286 | 1, 9, 11, 12, 14 |
| llm_only | 5 | 2.779 | 0.224 | 3.529 | 3, 5, 7, 13, 15 |

Exact permutation tests (two-sided, difference of mean best scores):

- ours vs score_only: difference -0.101, p = 0.44
- ours vs llm_only: difference -0.081, p = 0.49
- score_only vs llm_only: difference +0.021, p = 0.87

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 | after 20 |
|---|---|---|---|---|---|
| ours | 3.130 | 2.762 | 2.698 | 2.565 | 2.564 |
| score_only | 3.123 | 2.893 | 2.790 | 2.671 | 2.671 |
| llm_only | 3.443 | 2.929 | 2.803 | 2.779 | 2.768 |

### Reliability (candidates by outcome)

| Mode | ok | cost check | prepare | reading the reply | loading the code | running |
|---|---|---|---|---|---|---|
| ours | 71 | 13 | 11 | 2 | 2 | 1 |
| score_only | 75 | 14 | 6 | 2 | 2 | 1 |
| llm_only | 70 | 21 | 7 | 2 | 0 | 0 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | 8/13 (62%) | 1/31 (3%) |
| stuck at a bound → parameter gone | 3/13 (23%) | 10/31 (32%) |
| no effect → parameter gone | 11/12 (92%) | 8/16 (50%) |
| unflagged → parameter gone (control) | 129/390 (33%) | 170/450 (38%) |
| unflagged, kept → a bound widened (control) | 31/261 (12%) | 22/280 (8%) |
| replies using the report's terms | 28/100 (28%) | 4/100 (4%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 100 | 320k | 1204k | $5.12 |
| score_only | 100 | 379k | 1100k | $4.76 |
| llm_only | 100 | 327k | 681k | $3.03 |

Plots: `test-by-contrast-channels-64-precond.png`, `search-channels-64-precond.png`

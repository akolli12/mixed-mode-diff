# Idea 2 summary (9 runs)

## channels, N = 64, frame `precond`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| channels64-precond-ours-r1 | ours | 3.280 | 4.327 | 0.871 | 161.2 | 20004 | 0 | 6 | test_rescored.json |
| channels64-precond-ours-r2 | ours | 3.286 | 3.669 | 1.554 | 75.9 | 1761 | 0 | 2 | test_rescored.json |
| channels64-precond-ours-r3 | ours | 3.285 | 3.750 | 1.958 | 61.1 | 80 | 0 | 3 | test_rescored.json |
| channels64-precond-score_only-r1 | score_only | 3.278 | 3.582 | 1.605 | 56.9 | 1447 | 0 | 1 | test_rescored.json |
| channels64-precond-score_only-r2 | score_only | 3.301 | 4.958 | 0.794 | 63.0 | 90418 | 0 | 8 | test_rescored.json |
| channels64-precond-score_only-r3 | score_only | 3.291 | 4.171 | 0.731 | 99.2 | 14276 | 0 | 5 | test_rescored.json |
| channels64-precond-llm_only-r1 | llm_only | 3.541 | 3.883 | 1.467 | 23.3 | 6847 | 0 | 4 | test_rescored.json |
| channels64-precond-llm_only-r2 | llm_only | 3.545 | 5.979 | 0.868 | 1053.1 | 944459 | 0 | 9 | test_rescored.json |
| channels64-precond-llm_only-r3 | llm_only | 3.522 | 4.563 | 0.990 | 220.2 | 34315 | 0 | 7 | test_rescored.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 3 | 3.915 | 0.359 | 3.284 | 2, 3, 6 |
| score_only | 3 | 4.237 | 0.691 | 3.290 | 1, 5, 8 |
| llm_only | 3 | 4.808 | 1.069 | 3.536 | 4, 7, 9 |

Exact permutation tests (two-sided, difference of mean best scores):

- ours vs score_only: difference -0.322, p = 0.70
- ours vs llm_only: difference -0.893, p = 0.20
- score_only vs llm_only: difference -0.571, p = 0.60

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 | after 20 |
|---|---|---|---|---|---|
| ours | 2.559 | 1.643 | 1.467 | 1.403 | 1.403 |
| score_only | 2.559 | 1.707 | 1.191 | 1.062 | 1.039 |
| llm_only | 2.883 | 1.526 | 1.364 | 1.092 | 1.072 |

### Reliability (candidates by outcome)

| Mode | ok | running | tuning | prepare | training loss |
|---|---|---|---|---|---|
| ours | 31 | 24 | 4 | 1 | 0 |
| score_only | 41 | 10 | 5 | 4 | 0 |
| llm_only | 51 | 3 | 0 | 3 | 3 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | – | 2/18 (11%) |
| stuck at a bound → parameter gone | – | 1/18 (6%) |
| no effect → parameter gone | 70/83 (84%) | 47/122 (39%) |
| unflagged → parameter gone (control) | 111/435 (26%) | 159/485 (33%) |
| unflagged, kept → a bound widened (control) | 42/324 (13%) | 32/326 (10%) |
| replies using the report's terms | 16/60 (27%) | 0/60 (0%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 60 | 233k | 176k | $0.93 |
| score_only | 60 | 288k | 322k | $1.56 |
| llm_only | 60 | 265k | 366k | $1.72 |

Plots: `test-by-contrast-channels-64-precond.png`, `search-channels-64-precond.png`

# Idea 2 summary (9 runs)

## channels, N = 64, frame `solver`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| channels64-solver-ours-r1 | ours | 3.529 | 3.444 | 2.113 | 20.2 | 47 | 42 | 5 | test.json |
| channels64-solver-ours-r2 | ours | 3.528 | 3.651 | 2.923 | 5.0 | 178 | 95 | 9 | test.json |
| channels64-solver-ours-r3 | ours | 3.523 | 3.114 | 2.275 | 6.5 | 33 | 39 | 1 | test.json |
| channels64-solver-score_only-r1 | score_only | 3.525 | 3.296 | 2.571 | 3.8 | 331 | 58 | 4 | test.json |
| channels64-solver-score_only-r2 | score_only | 3.528 | 3.544 | 2.231 | 16.1 | 340 | 39 | 6 | test.json |
| channels64-solver-score_only-r3 | score_only | 3.526 | 3.221 | 2.369 | 6.1 | 107 | 40 | 3 | test.json |
| channels64-solver-llm_only-r1 | llm_only | 3.559 | 3.630 | 2.808 | 4.4 | 1026 | 79 | 8 | test.json |
| channels64-solver-llm_only-r2 | llm_only | 3.556 | 3.216 | 1.780 | 9.4 | 976 | 13 | 2 | test.json |
| channels64-solver-llm_only-r3 | llm_only | 3.555 | 3.567 | 3.417 | 1.4 | 2 | 144 | 7 | test.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 3 | 3.403 | 0.271 | 3.527 | 1, 5, 9 |
| score_only | 3 | 3.354 | 0.169 | 3.526 | 3, 4, 6 |
| llm_only | 3 | 3.471 | 0.223 | 3.557 | 2, 7, 8 |

Exact permutation tests (two-sided, difference of mean best scores):

- ours vs score_only: difference +0.049, p = 0.80
- ours vs llm_only: difference -0.068, p = 0.70
- score_only vs llm_only: difference -0.118, p = 0.50

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 | after 20 |
|---|---|---|---|---|---|
| ours | 3.472 | 3.472 | 3.237 | 3.172 | 3.123 |
| score_only | 3.469 | 3.333 | 3.164 | 3.164 | 3.147 |
| llm_only | 3.520 | 3.447 | 3.427 | 3.420 | 3.420 |

### Reliability (candidates by outcome)

| Mode | ok | cost check | prepare | reading the reply | tuning |
|---|---|---|---|---|---|
| ours | 45 | 9 | 5 | 0 | 1 |
| score_only | 36 | 16 | 7 | 1 | 0 |
| llm_only | 35 | 15 | 9 | 1 | 0 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | 6/34 (18%) | 5/31 (16%) |
| stuck at a bound → parameter gone | 8/34 (24%) | 17/31 (55%) |
| no effect → parameter gone | 3/5 (60%) | 1/2 (50%) |
| unflagged → parameter gone (control) | 56/144 (39%) | 56/129 (43%) |
| unflagged, kept → a bound widened (control) | 13/88 (15%) | 16/73 (22%) |
| replies using the report's terms | 12/60 (20%) | 2/60 (3%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 60 | 149k | 952k | $3.95 |
| score_only | 60 | 167k | 852k | $3.57 |
| llm_only | 60 | 164k | 742k | $3.12 |

Plots: `test-by-contrast-channels-64-solver.png`, `search-channels-64-solver.png`

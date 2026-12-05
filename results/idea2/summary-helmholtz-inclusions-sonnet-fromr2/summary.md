# Idea 2 summary (3 runs)

## helmholtz_inclusions, N = 64, frame `precond`

### Final quality (test split, best program of each run; lower is better)

Score = mean log10 work in matvec equivalents (or iterations, for runs scored before the work score). Rank is among the runs in this table.

| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |
|---|---|---|---|---|---|---|---|---|---|
| helmholtz-inclusions-ours-sonnet-fromr2-r1 | ours | 3.203 | 3.181 | 1.702 | 21.8 | 109 | 0 | 1 | test.json |
| helmholtz-inclusions-score_only-sonnet-fromr2-r1 | score_only | 3.242 | 3.227 | 1.709 | 22.7 | 99 | 0 | 2 | test.json |
| helmholtz-inclusions-llm_only-sonnet-fromr2-r1 | llm_only | 3.232 | 3.242 | 1.755 | 22.3 | 117 | 0 | 3 | test.json |

| Mode | Runs | Mean best | SD | Mean start | Ranks |
|---|---|---|---|---|---|
| ours | 1 | 3.181 | – | 3.203 | 1 |
| score_only | 1 | 3.227 | – | 3.242 | 2 |
| llm_only | 1 | 3.242 | – | 3.232 | 3 |

### Search efficiency (best validation score after each LLM call)

| Mode | after 0 | after 5 | after 10 | after 15 |
|---|---|---|---|---|
| ours | 3.040 | 2.960 | 2.947 | 2.947 |
| score_only | 3.022 | 3.012 | 2.942 | 2.942 |
| llm_only | 3.031 | 3.031 | 3.031 | 3.026 |

### Reliability (candidates by outcome)

| Mode | ok |
|---|---|
| ours | 15 |
| score_only | 15 |
| llm_only | 15 |

### Use of the gradient report

For every parameter of the parent program, what the next program did with it. `ours` is shown the report; `score_only` gets the same report computed but not shown, so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.

| | ours | score_only |
|---|---|---|
| stuck at a bound → bound widened | 0/6 (0%) | – |
| stuck at a bound → parameter gone | 0/6 (0%) | – |
| no effect → parameter gone | – | – |
| unflagged → parameter gone (control) | 0/147 (0%) | 0/125 (0%) |
| unflagged, kept → a bound widened (control) | 14/147 (10%) | 3/125 (2%) |
| replies using the report's terms | 10/15 (67%) | 0/15 (0%) |

### Cost

| Mode | Calls | Tokens in | Tokens out | Dollars |
|---|---|---|---|---|
| ours | 15 | 135k | 86k | $1.13 |
| score_only | 15 | 124k | 83k | $1.08 |
| llm_only | 15 | 118k | 86k | $1.10 |

Plots: `test-by-contrast-helmholtz_inclusions-64-precond.png`, `search-helmholtz_inclusions-64-precond.png`

# Step rules vs uncorrected TextGrad and derivative-free baselines (20 problems)

Median over problems of log10((f_best − f*) / (f(θ0) − f*)); lower is better.

| Method | 10 evaluations | 20 evaluations | 30 evaluations | 40 evaluations | 60 evaluations | 5 LLM steps | 10 LLM steps | 20 LLM steps |
|---|---|---|---|---|---|---|---|---|
| TextGrad, uncorrected | -0.18 | -0.25 | -0.35 | -0.35 | -0.35 | -0.03 | -0.18 | -0.25 |
| TextGrad + accept | -0.13 | -0.31 | -0.31 | -0.31 | -0.31 | -0.08 | -0.13 | -0.31 |
| TextGrad + backtrack3 | -0.19 | -0.37 | -0.39 | -0.40 | -0.40 | -0.19 | -0.33 | -0.40 |
| TextGrad + search3 | -0.12 | -0.17 | -0.27 | -0.32 | -0.45 | -0.17 | -0.27 | -0.45 |
| (1+1)-ES (median of seeds) | -0.23 | -0.38 | -0.53 | -0.68 | -0.83 | – | – | – |
| Nelder–Mead | -0.01 | -0.12 | -0.25 | -0.40 | -0.53 | – | – | – |

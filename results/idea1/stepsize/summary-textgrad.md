# Step-length corrections (textgrad proposals, 7606 steps, 7 families)

Gain: loss decrease as a fraction of the best α on the grid (clipped to [-1, 1]); worse: fraction of steps where the loss went up. Learned rows are fitted leave-one-family-out.

| Policy | Loss evaluations per step | Mean gain | Median gain | Worse |
|---|---|---|---|---|
| none | 1 | 0.233 | 0.171 | 0.44 |
| constant | 1 | 0.285 | 0.260 | 0.37 |
| accept | 1 | 0.408 | 0.171 | 0.00 |
| calibrated | 1 | 0.236 | 0.254 | 0.44 |
| calibrated+accept | 1 | 0.402 | 0.254 | 0.00 |
| backtrack-3 | 3 | 0.515 | 0.561 | 0.00 |
| calibrated+backtrack-3 | 3 | 0.509 | 0.542 | 0.00 |
| search-3 | 3 | 0.557 | 0.810 | 0.00 |
| search-5 | 5 | 0.655 | 1.000 | 0.00 |
| oracle | 11 | 0.744 | 1.000 | 0.00 |

Mean gain by family (rows: policies):

| Policy | logcosh | logistic | quadratic | rosenbrock | solver_chebyshev | solver_richardson | solver_sor |
|---|---|---|---|---|---|---|---|
| none | 0.32 | 0.25 | 0.17 | 0.18 | 0.24 | 0.21 | 0.31 |
| constant | 0.35 | 0.21 | 0.34 | 0.26 | 0.25 | 0.16 | 0.32 |
| accept | 0.44 | 0.36 | 0.39 | 0.42 | 0.45 | 0.41 | 0.44 |
| calibrated | 0.33 | 0.20 | 0.20 | 0.21 | 0.20 | 0.24 | 0.09 |
| calibrated+accept | 0.42 | 0.34 | 0.41 | 0.44 | 0.40 | 0.39 | 0.34 |
| backtrack-3 | 0.51 | 0.41 | 0.54 | 0.56 | 0.58 | 0.52 | 0.55 |
| calibrated+backtrack-3 | 0.47 | 0.41 | 0.56 | 0.59 | 0.50 | 0.48 | 0.52 |
| search-3 | 0.59 | 0.48 | 0.56 | 0.54 | 0.59 | 0.57 | 0.65 |
| search-5 | 0.66 | 0.56 | 0.68 | 0.66 | 0.67 | 0.69 | 0.70 |
| oracle | 0.73 | 0.66 | 0.76 | 0.76 | 0.78 | 0.82 | 0.76 |

Fitted on the other families (β = constant multiplier; calibration log2 α ≈ a + b log2(|d|/|θ|)):

| Held-out family | β | a | b | Steps |
|---|---|---|---|---|
| logcosh | 0.5 | -0.68 | -0.30 | 1937 |
| logistic | 0.5 | -0.54 | -0.33 | 1096 |
| quadratic | 0.5 | -0.44 | -0.29 | 2042 |
| rosenbrock | 0.5 | -0.43 | -0.29 | 1174 |
| solver_chebyshev | 0.5 | -0.53 | -0.31 | 240 |
| solver_richardson | 0.5 | -0.58 | -0.29 | 877 |
| solver_sor | 0.5 | -0.52 | -0.32 | 240 |

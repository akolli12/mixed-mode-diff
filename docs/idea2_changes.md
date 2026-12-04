# Changes to the Idea 2 code after the first Kimi pilots

Notes for Artemis on what was changed in the Idea 2 code (and in `python/idea1/llm.py`),
why, and how to check it. All three rounds are committed (round 1 in f6592fd, rounds 2 and 3
and the summary script in cfcd651). Round 1 is backward compatible: the seeds and any
program without `prepare` behave exactly as before. Rounds 2 and 3 change the score of every
program.

In short:
- **Round 1** (after the first pilots): an optional `prepare(P)` that runs outside Enzyme
  (for factorisations Enzyme cannot differentiate), a prompt that asks for one complete
  program, picking the last complete code block, a hint when autodiff fails, streaming
  Kimi calls.
- **Round 2** (after Phase 1a round 1 was gamed by expensive iterations): score = mean log10
  work in matvec equivalents, a cost check that rejects programs above 50 matvecs per
  iteration, one BLAS thread.
- **Round 3** (after round 2 was gamed through `prepare`): prepare and setup count as work,
  a steadier cost measurement, API outages waited out instead of using up calls, silenced
  Julia 1.12 warnings, `rescore.py` and `summarize.py`.

What the runs found is in `docs/idea2_runs.md` ("Results so far (draft)" and the Results log).

## Why: what the pilots showed

| Pilot | What happened | Fix |
|---|---|---|
| `pilot-channels64-precond-ours` (thinking on) | Kimi ran out of its 32k output tokens before writing code. | Decision 1: `kimi-k2.6:nothink`. |
| first `nothink` tries | Replies held 23–29 drafts of the program and were cut off at 32k tokens, so the **last** ```julia block (the one `extract_code` took) was a fragment. | Prompt asks for one complete block; `extract_code` takes the last *complete* program (1, 2 below). |
| same | Programs ran `lu` / `\` on matrices that depend on θ. Enzyme fails. | Prompt rule (1). |
| `pilot2-channels64-precond-ours` | Worked: most candidates evaluated and tuned. | – |
| `pilot2-channels64-solver-ours` | 4 of 5 failed during tuning with Enzyme errors on LAPACK `getrf` (from `inv`/`lu`) and `syevr` (from `eigen`) inside `init`, **even on matrices built only from P**. Enzyme has no rules for these calls, so they crash autodiff even when they don't depend on θ. (`cholesky` + `ldiv!` and BLAS `mul!` did work.) | Optional `prepare(P)` that runs outside autodiff (3–5 below). |
| solver pilot stalled for > 15 min at 0 % Julia CPU | The original `llm.py` waited on an API answer that never arrived (900 s timeout + 2 hidden OpenAI-client retries). | Streaming `llm.py` (6 below). |

## 1. `python/idea2/prompts.py`

- **Interfaces:** both frames now say that a program can optionally define
  `prepare(P) -> C` for work that does not depend on θ, in which case the first function
  becomes `setup(P, C, θ)` (precond) or `init(P, C, θ)` (solver).
- **New rule:** "Automatic differentiation goes through everything except prepare, and it
  cannot go through computing matrix factorisations, inverses or decompositions (lu,
  cholesky, qr, eigen, svd, inv, \\). Compute all of these in prepare(P), which runs once
  per problem without differentiation and must not use θ. The other functions can use the
  results freely: apply a Cholesky factor F from prepare with ldiv!(y, F, x), or an inverse
  with mul!. An exact coarse solve this way (a coarse matrix built from P, factorised in
  prepare) is usually much stronger than a few iterations of a simple method. Never
  factorise or invert a matrix that depends on θ."
  - The first version of this rule said "use their results only through mul!" and "use a
    few iterations of a simple iterative method instead". In `pilot3-channels64-precond-ours`
    Kimi then replaced the exact coarse solve (`cholesky` + `ldiv!`, used by all of
    pilot2's programs) with 3 damped-Jacobi sweeps, and the best test score got much worse
    (1.743 in pilot2 → 2.505). Pilot2 had shown that `cholesky` + `ldiv!` on a matrix built
    from P works with Enzyme (pilot2 even computed the factor in `setup`); what fails is
    `inv`/`lu`/`eigen`. The rule now says that applying a factor from `prepare` with `ldiv!`
    is fine, and that an exact coarse solve is usually the stronger choice.
- Package rule now adds "(so no SparseArrays: store small sparse operators as dense
  matrices or index/value vectors)", since some programs did `using SparseArrays`.
- "setup may precompute anything from P" → "prepare may precompute anything from P".
- **Reply format:** the system prompt ends "Reply with a short explanation of your idea
  (a few sentences), then the complete program in exactly one ```julia code block. Do not
  write drafts, alternatives or partial code blocks: only a complete program is used, and
  very long replies are cut off before they finish." The user prompt's last line matches.
- The `\` in the prompt text is escaped (`\\\\` in the source) so Python no longer prints a
  `SyntaxWarning: invalid escape sequence`.

## 2. `python/idea2/search.py`

- `extract_code(reply)` returns `(code, n_blocks)`: the **last block that is a complete
  program** (contains `const THETA0`, `const LOWER`, `const UPPER`, `const THETA_NAMES` and
  `precond!` or `step!`), instead of simply the last block.
- If no block is complete, the error shown to the LLM says how many blocks there were and
  that the reply may have been cut off, and asks for one complete block (before it always
  said "no ```julia code block in the reply").

## 3. `julia/idea2/harness.jl`

- Header documents the optional `prepare(P) -> C`.
- `run_precond`, `run_solver`, `problem_loss`, `iterations_precond`, `iterations_solver`
  take an extra argument `C` after `P`, and call `setup_f(P, C, θ)` / `init_f(P, C, θ)`.
- `Candidate` has two new fields: `prep` (the program's `prepare`, or `P -> nothing`) and
  `cache::IdDict` (C per problem, so `prepare` runs once per problem per candidate).
  `f1` is now always called as `f1(P, C, θ)`.
- `load_candidate`:
  - if the program defines `prepare`, its `setup`/`init` must have a 3-argument method,
    otherwise a clear error;
  - if not, `setup`/`init` must have a 2-argument method and is wrapped as
    `(P, C, θ) -> f1(P, θ)`, so **old programs and the seeds are unchanged**.
  - helper `takes_args(f, k)` checks the arity with `methods`.
- `prepared(c, P)` returns the cached C (computing it with `invokelatest` the first time).
- `loss_and_grad`: C is computed **outside** `autodiff` and passed as `Const(C)` (between
  `Const(P)` and `Duplicated(θ, dθ)`), so Enzyme never looks inside `prepare`.
- `mean_loss` and `evaluate_iterations` pass `prepared(c, P)` as well.

## 4. `julia/idea2/server.jl`

- `evaluate` has a new first stage `"prepare"`: it runs `prepared` for every train and
  validation problem and records `prepare_seconds` in the result (so an expensive prepare
  is visible, and a crash in prepare is reported as its own stage).
- `AD_HINT`: when an error message contains "Enzyme", the error shown to the LLM starts
  with a short explanation (factorisation/inverse/decomposition inside the differentiated
  functions → move it into `prepare`, use the result via `mul!` or `ldiv!`). The raw Enzyme error is
  long and gets truncated, so the useful part would otherwise be lost.

## 5. Tests: `julia/idea2/check_harness.jl` and new `julia/idea2/tests/`

- New `tests/precond_block_jacobi_prepare.jl`: 4×4-cell block Jacobi. `prepare(P)` builds
  the block index sets and their inverses with `inv` (exactly what failed in the pilot);
  `precond!` applies them with `mul!`, blended with θ[2]·Jacobi.
- New `tests/solver_block_jacobi_prepare.jl`: the same blocks as a stationary solver,
  x += ω·B⁻¹r + β·(momentum), θ = (ω, β), θ0 = [0.8, 0], bounds [0, 0]–[1.5, 0.99].
- `check_harness.jl` now runs the two seeds **and** these two tests (paths are relative to
  `julia/idea2/`).

## 6. `python/idea1/llm.py` (shared by Idea 1 and Idea 2)

Kimi calls are **streamed**: a call is abandoned only if no data arrives for 300 s
(`STREAM_IDLE_TIMEOUT`) or it is still streaming after 3600 s (`MAX_CALL_SECONDS`).
`max_retries=0` turns off the OpenAI client's hidden retries; only the visible
`QUICK_RETRIES` loop retries, and it prints why. Token counting is unchanged (usage comes in
the last chunk). This is the version used for the Idea 1 models-k3 run.

## 7. Docs

- `docs/idea2.md`: interface table and a paragraph on `prepare`, the rules and `AD_HINT`.
- `docs/idea2_runs.md`: steps 2–3 updated (history, check commands, `pilot3-…` names).
- Housekeeping: ILU(0) replaced by symmetric Gauss–Seidel in `README.md`, `docs/idea2.md`
  and the `python/baselines.py` docstring; `docs/idea1_runs.md` updated (models-k3 done,
  history = last 10, streaming `llm.py`).

## How to check

```
julia --project=julia julia/idea2/check_harness.jl channels 64
```
Expected: the two seeds give the same numbers as before (precond 2.807 → 2.657 …); the two
tests load, Enzyme's gradient agrees with finite differences, and tuning lowers the loss.

```
python/.venv/bin/python python/idea2/search.py --model mock --iterations 4 \
    --train 1 2 --val 5 6 --test 1 2 --name mock-test
rm -r results/idea2/mock-test
```
Expected: runs end to end as before (results now also have `prepare_seconds`).

Then rerun the Kimi pilots as `pilot3-channels64-precond-ours` and
`pilot3-channels64-solver-ours` (`docs/idea2_runs.md`, steps 2–3).

---

# Round 2 (2026-11-18): scoring by work instead of iterations

## Why

Phase 1a (step 5: `channels`, `precond`, 3 modes × 3 repeats, 20 calls each) was scored
by mean log10 iterations. Every run "improved" a lot (test 2.71 → 0.73–1.96), but the best
programs built dense multilevel coarse spaces (dense n × n_c prolongations with n_c up to
1024, often 3–4 levels, each factorised in `prepare`). Their iterations cost 15× to
24,000× the starting program's, so every one of the 9 best programs was **slower** than the
tuned starting program in wall-clock time (1.7× to 190×). The score rewarded near-direct
solvers. It also caused most failures: 36 of the 59 failed candidates were programs too
slow to finish in 900 s, which cost 15 minutes each and told the LLM only "took longer
than 900 s". `ours` was hit hardest (24 timeouts vs 10 for `score_only` and 3 for
`llm_only`). The round-1 results are kept in `results/idea2/iteration-score/`.

## What changed

**`julia/idea2/harness.jl`**
- Header: describes the work-based score.
- `const MAX_COST = 50.0`: the most matvecs one `precond!`/`step!` call may cost.
- `BLAS.set_num_threads(1)`: the first check run measured the dense test program at 46.8
  matvecs at the cost check and about 210 later in the same run. Multithreaded BLAS makes
  dense products look cheaper than they are (matvec! is single-threaded), and how much
  cheaper depends on what else is running. With one thread the measured cost reflects the
  work done and is stable across runs started side by side.
- New `seconds_per_call(f; target)`: times `f()` over enough calls to take ≥ 10 ms.
- New `cost_per_iteration(c, θ, P; reps = 3, limit = Inf)`: runs `setup`/`init`, then times
  one `precond!`/`step!` call and one `matvec!` back to back in the same process, and
  returns the ratio (minimum over 3 repeats). A ratio of two timings taken together is
  much less sensitive to machine load (e.g. three runs at once) than wall-clock time.
  Stops repeating once the cost is clearly above `limit`. Exact operation counts are not
  possible for arbitrary LLM code, hence timing.
- `evaluate_iterations`: computes the cost (mean over the first and last problem, i.e.
  lowest and highest contrast). Work per problem = effective iterations × (1 + cost); the
  1 is the fixed part of an iteration (one `matvec!` plus a few vector operations in CG or
  the residual update). **`score` is now mean log10 work** (= the old score +
  log10(1 + cost)). New fields: `iteration_score` (the old score, kept for the paper),
  `cost_per_iteration`, `median_work_by_contrast`. The `test` command uses the same
  function, so test scores are work-based too.
- Enzyme tuning of θ is unchanged: cost per iteration comes from the program's structure,
  which the LLM chooses, not from θ.

**`julia/idea2/server.jl`**
- `MAX_PREPARE_SECONDS = 60`: `prepare` for all training + validation problems together
  must finish within 60 s (pilot programs took about 1 s).
- New stage **"cost check"** between "prepare" and "tuning": measures the cost at THETA0
  on one validation problem; above `MAX_COST` the candidate fails at once with a message
  giving the measured cost, the limit, and the usual cause (dense matrices with n rows; use
  index vectors). This replaces most 15-minute timeouts with an immediate, actionable
  error, and the cost is stored as `cost_check`.

**`python/idea2/prompts.py`**
- Goal: "as little work as possible", with work defined as iterations × (1 + cost), cost
  being one call of `precond!`/`step!` in matrix-vector products; "fewer iterations only
  help if each iteration stays cheap".
- The old rule "no dense n x n matrices" is replaced by: programs above 50 matvecs are
  rejected; no dense matrices with n rows or columns (e.g. a dense n × n_c prolongation),
  store prolongation/restriction as index or index/weight vectors; small dense coarse
  matrices are fine; `prepare` time is not counted but must stay within about a minute.
- `MAX_COST = 50` (must match `harness.jl`) and `APPLIED` (frame → function name).
- Feedback (all three modes alike): the cost per iteration, and a "median work" column in
  the validation table; the score is described as mean log10 work.

**`python/idea2/search.py`**: progress lines show the cost per iteration; the test lines
show the work score, the iteration-only score and the cost.

**Tests**
- New `julia/idea2/tests/precond_twolevel_dense.jl`: additive two-level preconditioner
  with a dense n × n_c prolongation (2 × 2 aggregates), the round-1 pattern. Expected cost
  above 50, so `check_harness.jl` only scores it.
- New `julia/idea2/tests/precond_twolevel_index.jl`: the same idea with 4 × 4 aggregates
  stored as an index vector; expected cost of a few matvecs.
- `check_harness.jl` runs both, prints every program's cost, and prints the work score
  next to the iteration-only score.

**Docs**: `docs/idea2.md` (loop description, work score, Part 2 item 1),
`docs/idea2_runs.md` (step 5 rerun note, step 14 marked done for the harness, round-1 runs
renamed `iteration-score/…`).

## How to check

```
julia --project=julia julia/idea2/check_harness.jl channels 64
```
Expected: the seeds and the two `prepare` tests behave as before (same iteration
numbers); the seeds cost about 1–3 matvecs; `precond_twolevel_index.jl` costs a few
matvecs; `precond_twolevel_dense.jl` costs more than 50 and is reported as rejected.

Then the mock loop, and a short Kimi pilot (`--iterations 5`, name `pilot5-…`) to see the
cost check and the new feedback in action before rerunning step 5.

---

# Round 3 (2026-11-21): prepare and setup count as work; API outages no longer use up calls

## Why

Phase 1a round 2 (work score) showed a new loophole: the work score counted only the
iterations, so a program could move expensive work into `prepare` (large factorisations)
and need very few iterations. `score_only`-r1, for example, used 0.13× the starting
program's work but 2× its wall-clock time on the test problems. In a real solve `prepare`
and `setup`/`init` run once per problem, so they are part of the cost (like the setup phase
of AMG). Separately, `ours`-r3 and `score_only`-r3 lost their last 9 and 4 calls to
"Connection error" (the Mac's network dropped), and each counted as one of the 20 calls.

## What changed

**`julia/idea2/harness.jl`**
- `Candidate` has a new field `prep_time::IdDict` (seconds `prepare` took per problem);
  `prepared(c, P)` records it when it first computes C.
- New `matvec_seconds(P)` (used by `cost_per_iteration` too) and
  `fixed_cost(c, θ, probs)`: prepare's median time over the problems (so the first call's
  compilation does not count) plus one warm `setup`/`init` call, both divided by the time of
  one `matvec!`.
- `evaluate_iterations`: work per problem = prepare + setup + effective iterations ×
  (1 + cost); `score` = mean log10 work. New fields `prepare_cost`, `setup_cost`.

**`python/idea2/prompts.py`**: the goal defines work as fixed + iterations × (1 + cost),
with fixed = prepare + setup/init; the rule now says prepare's time counts as work; the
feedback line shows the work before the first iteration (prepare and setup/init).

**`python/idea2/search.py`**: new `ask()`. An API error that means an outage (connection
error, 502/503/504, rate limit, service unavailable) is waited out with growing pauses
(30 s doubling to 5 min) for up to 30 min and does not use up a call; other errors and
longer outages still count as a failed call, as before.

**New `python/idea2/rescore.py`**: scores finished runs' best and starting programs again
on their test instances with the current harness (no LLM calls) and writes
`<run>/test_rescored.json` next to the original `test.json`. Lets runs made under older
scores be compared on the current one; the search itself still used the score of its time.

**`julia/idea2/check_harness.jl`**: prints prepare and setup cost.

**Julia 1.12 world-age warnings silenced**: `load_candidate` reads the program's constants and
functions with `Base.invokelatest(getfield, mod, …)` / `Base.invokelatest(isdefined, mod, …)`,
as the warning suggests, so the logs no longer repeat six warnings per candidate.

**Cost measurement made steadier** (`cost_per_iteration`): the check run showed the same
block-Jacobi program at 1.8 matvecs at the cost check and 2.9 a minute later, which moved
its score by 0.14 with identical iterations (the round-2 seed also varied 3.8–4.3). The
matvec and the program's call are now timed alternately, 5 times each for at least 20 ms,
and the minimum of each is used, so both timings see the same machine conditions.

## How to check

```
julia --project=julia julia/idea2/check_harness.jl channels 64
```
Expected: same iteration numbers as before; prepare cost about 0 for the two seeds (no
prepare) and larger for the `prepare` tests; the dense test still rejected.

**New `python/idea2/summarize.py`** (step 6; reads run folders only): per (family, N, frame)
group, the test results of each run's best program with means, ranks and exact permutation
tests between modes; best validation score after each call; failures by stage; whether the
next program acts on the gradient report (`ours` against `score_only`, which computes the
same report without seeing it); cost; and two plots. `--rescored` reads `test_rescored.json`.

---

# Round 4 (2026-11-30): other models through Prime Intellect

**`python/idea1/llm.py`** (shared with Part A; Kimi behaves exactly as before). Artemis and
Alaina each wrote a Prime Intellect engine the same day; they are merged, with Artemis's
version (commit 392cde3) as the base:
- `PrimeEngine` (Artemis): any model from `prime inference models` through Prime Intellect's
  OpenAI-compatible API (key `PRIME_API_KEY`, optional `PRIME_TEAM_ID` for team billing),
  spec `prime:<model id>@<effort>`, 64k-token output budget, same streaming and retries.
- Added from Alaina's version: the spec `prime:<model id>:<effort>` also works
  (`split_prime_spec`; the Sonnet runs use it); Prime models wait up to 900 s for the next
  chunk (`PRIME_IDLE_TIMEOUT`; `KimiEngine` now keeps its wait as `self.idle_timeout`),
  since gateway models may send nothing while they reason; `PRICES`, `model_id(spec)` and
  `cost_of(spec, tokens_in, tokens_out)` give list prices per model for cost reports.

**New `python/idea2/test_model.py`**: tries one or more models on the pipeline before a run:
a tiny call, then one real `ours` search step (parent = the tuned starting program of an
existing run, with its gradient report), then that program evaluated in Julia. Prints time,
tokens and cost, and saves each reply in `results/idea2/model-tests/`.

**`python/idea2/summarize.py`**: costs use each run's own model price (`cost_of`).

---

# Round 5 (2026-11-30): optional exploration rule

**Why.** In step 13 Sonnet mostly refines one design (two-level aggregation) from its second
call on, and the gradient report almost never flags a parameter (stuck at a bound or no
effect), so it has little to say. A prompt that asks for different ideas when progress
stalls may give the report more to work with.

**What.** `search.py --explore` turns on three things (all in `python/idea2/prompts.py`); off
by default, and without the flag both prompts are byte-for-byte the same as before (checked
for every mode and frame), so earlier runs keep their meaning. `config.json` records `explore`.
- `EXPLORE_RULE` (system prompt, every mode): when recent attempts improved the score little,
  try a substantially different idea instead of another small change, and expose the new
  design's continuous choices as θ with honest ranges.
- `BLEND_RULE` (system prompt, every mode): where unsure between two components, include both
  and blend them with a tunable weight α ∈ [0, 1] (or per level / per region weights), so that
  tuning makes the structural choice and a weight ending at 0 or 1 says which to keep (the idea
  behind differentiable architecture search). Both components count towards the cost.
- A note in the gradient report (`ours` only) when tuning has converged (`_tuning_converged`:
  the training loss moved < 0.02 and no value moved > 2% of its range): "the numbers are
  already near their best for this design; further gains must come from changing the
  structure". It would have fired on 30 of the 56 reports in the step-13 Sonnet `ours` runs so far
  (Sonnet copies the tuned values back into THETA0), against 16 of 76 in Kimi's round 3.

Considered but not done yet: reporting *where* the solver struggles (error by region:
channels vs background, and Enzyme's sensitivity of the loss to the coefficient field) and
search changes (several variants per call, or editing a non-best parent). The first is more
work and is not a gradient with respect to θ; the second changes the search for every mode.

**Fix (2026-11-30): `summarize.py` costs without litellm.** Where `llm.py` cannot be imported
(no litellm), `summarize.py` used to fall back to Kimi's prices, which understated Sonnet's
runs (step 13 shown as $3.08; it cost $7.34). It now reads the `PRICES` table from `llm.py`
directly in that case.

---

# Round 6 (2026-12-02): Helmholtz family (step 18), not yet run end to end

**Status (2026-12-02 evening):** harness, seed and checks run and pass (`check-helmholtz.log`);
next: the mock search run and the baselines (commands below). The diffusion path is meant to be unchanged:
the diffusion prompts were checked byte for byte against the previous version, and the
harness changes give identical numbers for diffusion (see "Diffusion unchanged").

**Go/no-go check (done):** `julia/idea2/check_complex_enzyme.jl` differentiates a complex
GMRES with a complex shifted-Laplacian Jacobi preconditioner on real Helmholtz problems (up
to 16 wavelengths, 32 400 unknowns): Enzyme matches finite differences to ~1e-8 in all 8
cases, on Julia 1.11.9 and 1.12.4 (`results/idea2/check-complex-enzyme*.log`). So the
harness and the LLM's programs use complex arrays directly.

## What changed
- **New `julia/idea2/helmholtz.jl`** (included by `harness.jl`): `HelmholtzProblem` (fields
  in the prompt below), loading from `data/helmholtz/` (families `helmholtz_<medium>`:
  constant, layered, smooth, inclusions; the level is the frequency in wavelengths, 2–32; the
  grid grows with it), `matvec!`, and GMRES around the candidate's preconditioner:
  - training loss: log10 ‖b − A x_m‖/‖b‖ after m flexible-GMRES steps from x = 0 (right
    preconditioning, no restart), true residual, all loops (no BLAS calls on active vectors);
  - iterations: restarted flexible GMRES(30) to 1e-8;
  - work: as for diffusion, **plus GMRES's orthogonalisation** (step j of a cycle: 2j·n
    complex multiply-adds = 2j·n/nnz(A) matvecs), the same for every method. Without it a
    method with many iterations would look much cheaper than it is.
  - only the `precond` frame.
- **`harness.jl`**: `level(P)` (contrast for diffusion, frequency for Helmholtz) where results
  are grouped; `iteration_overhead(P, e)` (0 for diffusion); random vectors in the timings
  use the problem's element type; when problems differ in size (Helmholtz), fixed work
  (prepare + setup) is computed per size (`fixed_cost_by_size`) and the reported
  prepare/setup are those of the largest grid. The candidate prelude also imports
  `HelmholtzProblem`.
- **`server.jl`**: the problem lists accept both problem types.
- **`prompts.py`**: `SYSTEM_HELMHOLTZ` (problem, GMRES interface, complex vectors, `P.k2` for
  shifts, coarsest solves must be iterative when they depend on θ), Helmholtz media in
  `FAMILIES`, `STRUCTURAL_RULE_HELMHOLTZ`, and the level's name ("frequency (wavelengths)"
  instead of "contrast level") in the scores table and gradient report.
- **`search.py`**: default seed `precond_helmholtz_slmg.jl` for Helmholtz families; refuses
  the `solver` frame for them; passes the level's name to the user prompt.
- **New seed `julia/idea2/seeds/precond_helmholtz_slmg.jl`**: shifted Laplacian with the real
  PML, M = A + ((1 − α) − iβ) diag(k2), approximately inverted by one geometric multigrid
  V-cycle (every other node, bilinear interpolation, Galerkin coarse operators for A and
  diag(k2) kept separately so θ only combines them), **alternating line Gauss–Seidel**
  smoothing (x-lines then y-lines; the lines' tridiagonal factors are computed once in setup),
  and an exact coarsest solve (≤ 10 x 10) by Gaussian elimination written as loops, so Enzyme
  differentiates it although the matrix depends on θ. θ = (α, β, finest / other smoother
  weights, coarse-correction weight); THETA0 = (1, 1, 0.8, 0.8, 1).
  How it got there (2026-12-02, logs in `results/idea2/`): damped Jacobi and SOR do not
  converge on this operator, even on two grids, because the PML's complex stretching makes it
  strongly anisotropic (`diagnose_helmholtz_mg.jl`: the plain Laplacian gives textbook factors
  0.14–0.33, the stretched one ~1); replacing the PML by a damping layer in M made multigrid
  converge but M a ~10× worse preconditioner (`tests/precond_helmholtz_slmg_damped.jl`); line
  smoothing fixes it (`sweep_helmholtz_mg.jl`, `sweep-helmholtz-mg4.log`): with β ≥ 0.8 one
  V-cycle needs about as many GMRES iterations as the exact shifted Laplacian (ω = 0.6: fewer),
  at ~25 matvecs per cycle. With the textbook β = 0.5 the V-cycle diverges from 8 wavelengths
  on, hence β = 1 to start. `check-helmholtz.log`: Enzyme = finite differences (≤ 3e-5) on all
  5 parameters; 15 tuning steps took iterations at 2/4/8/16 wavelengths from 24/58/127/310 to
  16/32/73/176 (exact shifted Laplacian, β = 0.5: 16/28/65/146), with β tuned down to 0.34 and
  the coarse smoother weight to 0.37 — a combination the textbook rule (β ≥ 0.5) says fails.
- **BLAS bug (Apple M-series):** `LinearAlgebra.norm` (dznrm2) returned NaN for 5 of 8
  right-hand sides at 16 wavelengths (all entries finite; `dot` was fine). The Helmholtz code
  uses its own loops (`cnorm`, `cdot` in `helmholtz.jl`), and the Helmholtz prompt asks for
  loops too. The Helmholtz test split has 8 instances (not 16): `search.py` and the baselines
  use 1–8.
- **New tests** `julia/idea2/tests/precond_{identity,exact,exact_shifted}_helmholtz.jl` and
  **`julia/idea2/check_helmholtz.jl`** (problems, GMRES, the seed: Enzyme vs finite
  differences, tuning, iterations by frequency).
- **New `julia/idea2/helmholtz_baselines.jl`**: no preconditioner, exact shifted Laplacian
  (sparse LU), textbook shifted-Laplacian multigrid, and any run folders, on the test split.

## Diffusion unchanged
Work is `fixed + e·(1 + cost) + 0`, the same numbers in the same order, and the same timings. Prompts:
identical output for every mode × frame × flag combination and for user prompts (checked
with a script against the previous `prompts.py`).

## How to check (in this order)
```
julia +1.11 --project=julia julia/idea2/check_helmholtz.jl inclusions 2,4,8,16
julia +1.11 --project=julia julia/idea2/check_harness.jl channels 64        # diffusion still runs
JULIAUP_CHANNEL=1.11 python/.venv/bin/python python/idea2/search.py --family helmholtz_inclusions \
    --mode ours --model mock --iterations 3 --tune-steps 3 --m 20 --levels 2,4,8,16 --maxit 1000 --name mock-helmholtz
JULIAUP_CHANNEL=1.11 python/.venv/bin/python python/idea2/search.py --family helmholtz_inclusions \
    --mode ours --model mock --seed-only --m 20 --levels 2,4,8,16 --maxit 1000 --name helmholtz-inclusions-seed-tuned
OPENBLAS_NUM_THREADS=1 julia +1.11 --project=julia julia/idea2/helmholtz_baselines.jl inclusions \
    results/idea2/helmholtz-inclusions-seed-tuned
```
Training on 32 wavelengths (115 600 unknowns) would make each evaluation slow; search with
`--levels 2,4,8,16` and let the test split (all frequencies, including 32) show how the
programs extend.

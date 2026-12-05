# Idea 2 runs: what is left and how to run it

This is the run plan for the rest of the project, in the same format as
[idea1_runs.md](idea1_runs.md). Most of it is Idea 2 (Part B): an LLM writes a solver's
structure, Enzyme tunes its numbers, and in our mode a gradient report goes back to the LLM.
How the loop works, its files and its options are in [idea2.md](idea2.md); this file says
what to do, in what order, and records the status and result of each step.

Fill in **Who** when we split the work, update **Status** as steps finish, add one row per
finished run to the **Run log**, and write each step's headline result in the **Results log**
at the bottom.

## Update (2026-12-04, Alaina): Helmholtz (step 18) built and run, 3 modes × 3 repeats

Details: `docs/idea2_changes.md`, round 6 (what changed in the code and why), and the Results
log below (step 18). Short version:
- **Harness:** Helmholtz families `helmholtz_<medium>` (levels = frequency, 2–32 wavelengths,
  grid grows with it), complex arithmetic, flexible GMRES around the LLM's preconditioner,
  GMRES orthogonalisation counted as work. Enzyme handles complex code (checked against finite
  differences). Diffusion prompts and numbers unchanged.
- **Seed** (`seeds/precond_helmholtz_slmg.jl`): shifted Laplacian with the real PML, one
  multigrid V-cycle with alternating line Gauss–Seidel (point smoothers do not converge in the
  PML), exact coarsest solve as loops. Enzyme tuning alone takes it from 3.667 to 3.401 on test
  (iterations at 32 wavelengths 905 → 438, about the exact shifted Laplacian's 376).
- **Results** (Sonnet 5.5, `--explore`, 15 calls, `inclusions`, 3 repeats; test score rescored
  alone, mean log10 work): `ours` 3.283 (SD 0.04), `score_only` 3.335 (0.05), `llm_only` 3.401
  (0.05); tuned seed 3.393, textbook seed 3.661. **Tuning matters, the report does not
  measurably:** every `ours` run beats every `llm_only` run (p = 0.10, the smallest possible
  with 3 vs 3), `ours` vs `score_only` p = 0.30 (search-time scores: 3.300 vs 3.303, p = 0.90).
  The best program (`ours` r2, 3.235) needs 1.29× less work than the tuned seed and 2.7× less
  than the textbook settings; two `ours` programs need fewer iterations at 32 wavelengths than
  the exact shifted Laplacian. Same picture as diffusion: the LLM uses the report (58% of
  `ours` replies use its terms vs 2%) but it does not change what the search finds.
- **Caveat for the write-up:** in 2D a sparse direct solve of A (2.523) beats every iterative
  method here, and the exact shifted Laplacian by sparse LU (3.180) beats every LLM program;
  LLM programs may not use sparse factorisations. The claim is about pushing a scalable
  preconditioner, not the best way to solve these systems.
- **Bug worth knowing:** on Apple M-series, `LinearAlgebra.norm` of a complex vector returned
  NaN for some right-hand sides (BLAS `dznrm2`); the Helmholtz code uses its own loops.
- **Continuing from the best program (step 18b, 1 round):** seeded with `ours` r2's best program
  (its tuned θ as THETA0, so all modes start equal): `ours` 3.216, `score_only` 3.220,
  `llm_only` 3.246 against the start's 3.249 (rescored together). About 1.07× at most, near the
  noise (the same start program scores 3.235–3.249 across rescorings, and 3.203 vs 3.242 at
  search time); gains came at the trained frequencies (16 wavelengths: 112 → 92–106 iterations)
  while 32 wavelengths got worse (405 → 466–488). `llm_only` found nothing. So the search
  plateaus from a strong start, as with the AMG seed for diffusion.
- **Summary tables:** `results/idea2/summary-helmholtz-inclusions-sonnet/summary.md` (search-time
  scores, report usage, cost) and `results/idea2/baselines-work/helmholtz_inclusions-runs.md`
  (every program rescored alone; use these numbers).

## Update (2026-12-01, Artemis): Phase 2 result vs the best-configured AMG

Details: **[idea2_phase2.md](idea2_phase2.md), section 8**. Short version:
- **The earlier "pilot beats AMG 1.55×" does not hold against a well-configured AMG.** A
  sweep of AlgebraicMultigrid.jl settings (strength threshold, smoother, V/W, coarse size)
  finds a much better AMG (smoothed aggregation, ε = 0.08, forward/backward Gauss–Seidel), and
  the old pilot does not scale (27 → 76 iterations at 10⁸ from N = 128 to 256).
- **New AMG seed `seeds/precond_sa_amg_v2.jl`** matches that best AMG (ε = 0.08, near-null
  space carried to coarse levels, local prolongation weighting; the old seed had bugs there).
- **Fairer scoring** (`score_baselines.jl`): a *counted* score next to the timed one (passes
  over nonzeros), tuned AMG as a baseline, the AMG settings sweep, N = 64/128/256 (new N = 256
  `channels` data).
- **Phase 2 runs** (6 × 30 calls, Sonnet 5.5, `ours`, `--explore --structural`, N = 256,
  ~$9.40): the best programs do **1.1–1.17× less work than the best library AMG at N = 64,
  128 and 256** (counted; also slightly ahead timed), and ≈ 1.2× on `inclusions` without
  retraining. Modest: most of the gain is Enzyme-tuned weights on our AMG; the LLM's edits
  add a little (per-level correction weights, a cheaper residual). Long runs improved their
  starting programs by only ~0.03–0.05.
- New option `search.py --structural` (prompt: settings changes count as tuning; aim for new
  components); off by default.

## Update (2026-11-30 evening, Artemis): who runs what next

**Headline: the Sonnet pilot from the AMG seed beats library AMG at N = 128.** Test score
2.429 vs AMG-PCG 2.623 (Ruge–Stüben) and 2.677 (smoothed aggregation): about 1.55× less
work, at every contrast (work at 10⁸: 372 vs 471 matvecs). Scored by `score_baselines.jl`
together with all 30 Phase 1 best programs. Caveat as before: level with AMG if AMG alone is
credited with its operation count (≈ 2.43–2.46). Details: [idea2_phase2.md](idea2_phase2.md),
section 7.

**Alaina's Sonnet step-13 programs at N = 128:** 3 of 15 still beat AMG under the timed
rule (best 2.561), the rest fall behind (2.70–3.08): their exact coarse solves grow to
160–950 matvecs of setup. Programs found from the Jacobi seed at N = 64 do not scale,
whichever model found them.

**Plan, in parallel:**
- **Alaina:** step 13b, `--explore` (3 modes × 5 repeats, Jacobi seed, N = 64): does the
  gradient report pay off once the model explores?
- **Artemis:** step 16, long runs to beat AMG: AMG seed, N = 128, Sonnet 5.5 medium,
  `ours` and `score_only`, 3 repeats, 30 calls (without `--explore`, so step 13b stays
  the only test of it). Judged with `score_baselines.jl` at N = 128.

## Update (2026-11-30, Artemis)

Details in **[idea2_phase2.md](idea2_phase2.md)**. Steps 4 and 14 done for `channels`
(baselines scored by the harness itself, `julia/idea2/score_baselines.jl`): at N = 64 the
best Phase 1 programs are level with AMG-PCG, at N = 128 they fall behind. Step 15 done: an
AMG seed (`seeds/precond_sa_amg.jl`, `search.py --seed`, use `--m 10`) that scores like
AlgebraicMultigrid.jl. Step 11 done: `--model prime:<model id>@<effort>` (Prime
Intellect). A Kimi pilot from the AMG seed ran (no improvement in 5 calls). Next: a Claude
Sonnet 5.5 pilot, then Phase 2 runs from the AMG seed at N = 128.

## Update (2026-11-30, Alaina)

- **Model:** Claude Sonnet 5.5 for the stronger-model runs (decision 4). The two Prime
  Intellect engines written the same day are merged in `llm.py` (both `@effort` and `:effort`).
- **Step 12 (pilot) and step 13 (Sonnet, 3 modes × 5 repeats) are done.** Sonnet does about
  1.9× less work than Kimi in every mode, all 15 runs beat the tuned seed 5–16×, and 14 of 15
  score below AMG-PCG on Artemis's N = 64 table; but the three modes are identical
  (means 2.42–2.44, p ≥ 0.63), because every run settles on the same design within ~5 calls
  and the gradient report then has little to say. Details: Results log, step 13.
- **Step 13b (exploratory prompt, `--explore`) is done too:** Sonnet changed its behaviour
  (blend weights in 81 of 300 programs, more smoothed prolongations, the report flagged and
  Sonnet dropped more parameters), but all modes again land at the same level (2.41–2.45,
  p ≥ 0.32). On `channels` at N = 64 the feedback mode does not change what is found, with
  either model. Details: Results log, step 13b.
- **Costs corrected:** step 13 cost $7.34, not $3.08 (the summary had used Kimi's prices);
  step 13b $7.92.
- **Started: step A1** (step-length correction for Part A, with the professor's suggestion
  to learn the correction from paired text/exact gradients); see "Step A1".
- **For Artemis:** Sonnet's 15 best programs (`results/idea2/channels64-precond-*-sonnet-r*/`)
  can be scored at N = 128 against AMG with `score_baselines.jl`; that decides whether
  "competitive with AMG" survives a larger grid (Kimi's winners mostly did not). `--explore` is off by
  default, so it does not change anything else.

## Where things stood (2026-11-29)

**Done (Alaina):** pilots (steps 2–3), Phase 1a on `channels` + `precond` (step 5, three
rounds as the score was fixed; round 3 = full score, 5 repeats), Phase 1b on `channels` +
`solver` (step 7), the summary script (step 6) and the checkpoint (step 8). Step 9 (other
families) is skipped; see the note under step 8.

**Main results so far:** "Results so far (draft)" below. In short: (1) iteration counts get
gamed, so the score counts all the work (prepare + setup + iterations × (1 + cost), in
matvecs); (2) under that score every run beats the starting program (1.7–8× less work in
the precond frame), and `ours` has the best mean and smallest spread but is not
significantly better (p ≈ 0.45); (3) the LLM clearly acts on the gradient report (widens
stuck bounds 62% vs 3%, drops no-effect parameters 92% vs 50%). Tables and plots:
`results/idea2/summary-precond-round3/summary.md` (also `summary-solver/`).

**What changed in the code since the plan was written:** `docs/idea2_changes.md` (rounds 1–3,
all committed). The ones that matter for new work:
- programs may define `prepare(P)` (outside Enzyme) for factorisations; `setup`/`init` then
  take `(P, C, θ)`;
- the score is mean log10 work in matvecs, from `evaluate_iterations` in
  `julia/idea2/harness.jl` (`cost_per_iteration`, `fixed_cost`); programs above 50 matvecs
  per iteration are rejected (`MAX_COST`);
- `python/idea2/summarize.py` and `rescore.py` produce the tables from run folders.

**Open, for Artemis:**
- **Step 4 + 14: baselines in the same work units.** The full baseline sweep, reporting for
  Jacobi-, symmetric Gauss–Seidel- and AMG-PCG the work to 1e-8 per test problem in matvec
  equivalents as the harness counts it: setup (e.g. building the AMG hierarchy) as the
  fixed part, plus iterations × (1 + cost of one preconditioner application), on the same
  test split (channels, N = 64, 16 instances × 9 contrast levels). This is what the paper
  needs to say how the best programs compare with AMG.
- **Step 15: strong seeds.** Symmetric Gauss–Seidel and two-level smoothed-aggregation AMG
  in `julia/idea2/seeds/`, within the current rules: factorisations in `prepare`,
  prolongations stored as index/weight vectors (dense n-row matrices are rejected by the
  cost check), θ = smooth knobs only. `julia/idea2/tests/precond_twolevel_index.jl` is a
  small example of the pattern. Check them with `check_harness.jl`.
- **Step 16 onward** depends on the stronger model (steps 11–13, in progress).

**In progress (Alaina):** the engine for the stronger model (step 11), then a 5-call pilot
(step 12).

## What is being varied

| | Values | Option |
|---|---|---|
| Family | `channels`, `inclusions`, `barriers`, `lognormal_exponential`, `lognormal_gaussian` | `--family` |
| Search space (frame) | `precond` (a preconditioner inside flexible CG) or `solver` (a whole iterative method) | `--frame` |
| Feedback mode | `llm_only` (the LLM sets θ, sees the score), `score_only` (Enzyme tunes θ; the LLM sees the score and tuned θ), `ours` (also the gradient report) | `--mode` |
| Grid | N = 64 for the search; N = 128 only for the final generalization test | `--N` |
| Model | `kimi-k2.6:nothink` for Phase 1; GPT-6 Astra (Prime Intellect credits) for Phase 2 | `--model` |
| Repeats | 3 per configuration: the LLM is random, so one run per mode is not enough | in `--name` |
| Budget | 20 LLM calls per run, the same for every mode | `--iterations` |

Every run tunes on training instances 1–4, picks its best program on instances 5–8 (also
from the training file), and is scored at the end on all 16 test instances at every
contrast level. Name runs `<family><N>-<frame>-<mode>-r<repeat>`, e.g.
`channels64-precond-ours-r1`; add the model for non-Kimi runs, e.g.
`channels64-precond-ours-astra-r1`.

## Decisions to make first

| # | Decision | Options | Decided |
|---|---|---|---|
| 1 | Model and thinking for Phase 1 | `kimi-k2.6:nothink` (~$0.02 per call, fast). Thinking on ran out of its 32k output tokens before writing any code in the first pilot; it would need a larger `max_tokens` in `python/idea1/llm.py`, and costs ~$0.13+ and ~6 min per call. GPT-6 Astra is too expensive for all of Phase 1 (below). | `kimi-k2.6:nothink` |
| 2 | Who runs what | The steps form two tracks that can go in parallel: **runs** (pilots, Phase 1, summary script) and **code** (baselines, Prime Intellect engine, work counting, strong seeds). One track each is a natural split. | Alaina: Phase 1 and the Part A follow-up (pilots, Phase 1a–c, summary script, ablation, Astra pilot and Phase 1a with Astra, step-length correction). Artemis: the solver infrastructure and Phase 2 (baselines, Prime Intellect engine, work counting, strong seeds, Phase 2 runs, N = 128 test, Helmholtz, optional Part A runs). Together: the step 8 checkpoint and the final report. |
| 3 | How to spend the Prime Intellect credits | see "Budget and credits" below | Proposed: Alaina's $200 for steps 12–13 (~$60, rest in reserve); Artemis's $200 for step 16 and optional A3 (~$155). |
| 4 | Which stronger model (2026-11-30) | Shortlist from Prime Intellect's model list by evidence and price: Gemini 4 Carbon (3rd on Epoch's Capabilities Index, $2/$10) and Claude Sonnet 5.5 (top vendor-reported Terminal-Bench 4.0, $2/$10); the $8–10 / $40–50 models (Astra, Fable) would cost ~$15–25 per run. One real search step each (`test_model.py`): Gemini at medium effort reasoned for 19 min, used its whole 64k-token budget ($0.64) and was cut off mid-program; Sonnet at medium effort answered in 11 s ($0.02) with a complete program scoring 2.453 on validation (parent 3.140; Kimi's round-3 `ours` runs averaged 2.56 after 20 calls). Gemini was not retried at low effort. | Claude Sonnet 5.5 (`prime:anthropic/claude-sonnet-5.5:medium`) |

## Budget and credits

| Source | Amount | Used for | Spent so far |
|---|---|---|---|
| Kimi (Moonshot) API | prepaid balance | Part A (all stages), Phase 1 | Part A: ~$215–220 (sum of the stage table in `idea1_runs.md`) |
| Prime Intellect credits | $400 ($200 each, on our own accounts) | GPT-6 Astra: pilot, Phase 2, one Phase 1 comparison (steps 12, 13, 16) | $0 |

**Prime Intellect.** The credits cover their inference API as well as GPUs. The API is
OpenAI-compatible: base URL `https://api.pinference.ai/api/v1`, key in `.env` as
`PRIME_API_KEY` (Bearer token; add the `X-Prime-Team-ID` header to bill a team account).
List the available models and their prices with `GET /models` or `prime inference models`,
and use the model IDs exactly as listed. Its catalog includes **GPT-6 Astra**, OpenAI's
newest model. OpenAI's own price for it is $10 per million input tokens and $50 per million
output tokens (reasoning tokens count as output), with reasoning effort low to max; check
Prime Intellect's listed price, which may differ.

**What a Part B call costs** (input ≈ 3–6k tokens: the rules, the parent program and its
evaluation; output = the new program plus any reasoning):

| Model | Output per call (est.) | Cost per call (est.) | 20-call run | Phase 1a+1b (360 calls) | All of Phase 1 (1,800 calls) |
|---|---|---|---|---|---|
| `kimi-k2.6:nothink` | ~2–3k | ~$0.02 | ~$0.40 | ~$7 | ~$36 |
| GPT-6 Astra, low reasoning | ~5k | ~$0.30 | ~$6 | ~$110 | ~$540 |
| GPT-6 Astra, medium reasoning | ~15k | ~$0.80 | ~$16 | ~$290 | ~$1,400 |
| GPT-6 Astra, high reasoning | ~30k+ | ~$1.50+ | ~$30+ | ~$550+ | ~$2,700+ |

The Astra rows are estimates at OpenAI's list price; step 12 measures the real cost. Time
per call depends on how much it reasons: roughly 1–5 minutes at low to medium, on top of
the 15–60 s Julia evaluation, so a 20-call run takes about 30–120 minutes.

**Planned use of the $400 of Prime Intellect credits** (GPT-6 Astra at the estimates
above; about 1,300 calls at low reasoning or 500 at medium). Replace the estimates with
measured numbers after the pilot. If a medium-reasoning call costs much more than ~$1,
drop item 4 and use low reasoning for Phase 2 too.

| Use | Step | Setting | Calls | Est. cost | Spent |
|---|---|---|---|---|---|
| 1. Pilot: measure real cost and time per call | 12 | 5 calls at low + 5 at medium reasoning | 10 | ~$5 | |
| 2. Phase 2, the main use | 16 | best mode from Phase 1, medium reasoning, ~4 runs × 30–40 calls (strong and simple seeds) | ~140 | ~$110 | |
| 3. Phase 1a replicated with Astra | 13 | `channels`, `precond`, 3 modes × 3 repeats × 20 calls, low reasoning | 180 | ~$55 | |
| 4. Optional: Astra row in the Part A model table | A3 | 20 problems × 5 steps × 3 calls, low reasoning | 300 | ~$45 | |
| Reserve | | reruns, failed runs, price surprises | | ~$150–185 | |

The credits are on two separate accounts, so each of us runs with our own `PRIME_API_KEY`
(e.g. one person's $200 for Phase 2, the other's for the pilot and the Phase 1a
replication), or we put both in a team and send `X-Prime-Team-ID`.

## The steps, in order

**Track** says whether a step is runs (R) or code (C); the two tracks can go in parallel.
**Needs** lists the steps that must finish first. Kimi times and costs assume
`kimi-k2.6:nothink` and 15–60 s to evaluate a candidate in Julia, so roughly 15–30 minutes
per 20-call run. Several runs can go at once on different families (each starts its own
Julia process), CPU permitting.

| Step | What | Track | Needs | Who | Runs | LLM calls | Time | Cost | Status |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Setup and free checks (below) | – | – | each of us | – | 0 | 15 min | free | **done** on both machines |
| 1 | Housekeeping | C | – | Alaina | – | 0 | 10 min | free | **done** |
| 2 | Pilot, `precond` frame (Kimi) | R | 0 | Alaina | 1 | 5 | ~45–60 min | ~$0.10 | done (pilot4): test 2.714 → 2.031, no Enzyme failures; pilot2 (old harness) 1.743 |
| 3 | Pilot, `solver` frame (Kimi) | R | 0 | Alaina | 1 | 5 | ~45–60 min | ~$0.10 | done (pilot4): test 3.452 → 2.562, no Enzyme failures (pilot2: 4/5 failed) |
| 4 | Full baseline sweep (small code change, then run) | C | – | Artemis | – | 0 | ~1–2 h | free | `channels` N = 64 done in work units (`julia/idea2/score_baselines.jl`, see the results log); other families and N = 128 to do |
| 5 | Phase 1a: `channels`, `precond`, 3 modes (Kimi); round 3: 5 repeats | R | 2 | Alaina | 15 (round 3) | 300 | one night (3 terminals in parallel) | $12.91 (round 3) | done: round 3 (full score, 5 repeats), see the results log |
| 6 | Summary script `python/idea2/summarize.py` | C | write while 5 runs | Alaina | – | 0 | – | free | done (2026-11-22) |
| 7 | Phase 1b: `channels`, `solver`, 3 modes × 3 repeats (Kimi) | R | 3 | Alaina | 9 | 180 | one night (3 terminals) | $10.65 | done (full work score) |
| 8 | Checkpoint: do the modes differ on `channels`? | both | 5, 6, 7 | both | – | 0 | 1 h | free | done (2026-11-27): no significant difference; step 9 skipped |
| 9 | Phase 1c: the other 4 families × 2 frames × 3 modes × 3 repeats (Kimi) | R | 8 (only if the modes differ) | Alaina | 72 | 1,440 | ~1–2 days | ~$65 (measured: ~$0.60 per precond run, ~$1.20 per solver run); precond only ~$22 | skipped (2026-11-27) |
| 10 | Ablation of the report's parts (Kimi) | R + C | 5 | Alaina | 9–12 | 180–240 | ~4–6 h | ~$5 | to do |
| 11 | Engine for the stronger model in `python/idea1/llm.py` | C | – | Artemis and Alaina (both with Claude) | – | 0 | 1–2 h | free | done (2026-11-30): `--model prime:<model id>@<effort>` (Artemis, see `idea2_phase2.md`); merged with Alaina's version, so `prime:<model id>:<effort>` also works, Prime models wait up to 900 s for the next chunk, and `PRICES`/`cost_of` give costs per model; `python/idea2/test_model.py` tries a model on one search step |
| 12 | Stronger-model pilot (Claude Sonnet 5.5, chosen 2026-11-30; see decision 4) | R | 11 | Alaina | 1 | 5 | ~15–30 min | ~$0.20 | done (2026-11-30): see the run log |
| 13 | Phase 1a with Sonnet 5.5: `channels`, `precond`, 3 modes × 5 repeats | R | 8, 12 | Alaina | 15 | 300 | ~1.5 h (3 terminals) | $7.34 (at Sonnet's $2/$10 per M tokens) | done (2026-11-30), see the results log |
| 13b | Sonnet 5.5 with `--explore`: pilot (5 calls, `ours`), then 3 modes × 5 repeats on `channels` + `precond` | R | 13 | Alaina | 1 + 15 | 5 + 300 | a few hours | $7.92 (+ $0.05 pilot) | done (2026-11-30), see the results log |
| 14 | Work counting in the harness and baselines | C | 4 | Artemis | – | 0 | – | free | harness done early (2026-11-18, after step 5); baselines done for `channels` N = 64 (2026-11-30) |
| 15 | Strong seeds in Julia: symmetric Gauss–Seidel and two-level smoothed-aggregation AMG | C | – | Artemis | – | 0 | – | free | AMG done (`seeds/precond_sa_amg.jl`, multilevel, `search.py --seed`; use `--m 10`); SGS skipped (AMG is the target) |
| 16 | Phase 2 runs with the stronger model | R | 8, 12, 14, 15 | Artemis | ~4 | ~140 | ~5–8 h | ~$110 | done (2026-12-01): 6 runs × 30 calls, Sonnet 5.5, `ours`, `--explore --structural`, N = 256, from `precond_sa_amg_v2.jl` (3) and its pilot (3), ~$9.40; see the results log |
| 17 | Generalization: best programs at N = 128 (small script) | C + R | 16 | Artemis | – | 0 | ~1 h | free | done: Phase 2 programs scored at N = 64, 128, 256 and on `inclusions` 128 (`score_baselines.jl`, `-final` tables) |
| 18 | Helmholtz (stretch): GMRES harness, complex arithmetic, training loss; then 3 modes × 3 repeats | C + R | 16 | Alaina | 1 + 9 | 5 + 135 | ~10 h of runs | ~$11 | done (2026-12-04): harness, seed, checks, 3 modes × 3 repeats ($10.28 + $0.39 pilot); 18b, one round from the best program (2026-12-05, $3.31); see the results log |
| A1 | Part A: correcting the LLM's step length (Section 7.2 of the midterm) | C + R | – | Alaina | 20 problems | 0–600 | ~2 h | free–$10 | done (2026-11-30): offline analysis and trajectory runs ($20.83); next tries (`parabola`, `adaptive` step rules) listed in "Step A1" |
| A2 | Part A (optional): `blackbox` feedback, history without the code | C + R | – | Artemis | 20 | ~600 | ~1–2 h | ~$10 | optional |
| A3 | Part A (optional): GPT-6 Astra row in the model table | R | 11 | Artemis | 20 | 300 | ~3 h | ~$45 | optional |
| F | Final report and presentation | – | everything above | both | – | – | – | – | to do |

### Step 0. Setup and free checks (once per machine)

```
git pull
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
python3.11 -m venv python/.venv
python/.venv/bin/pip install -r python/requirements.txt
```

Keys go in `.env` at the repo root (git ignores it), one per line:

```
KIMI_API_KEY=sk-...
PRIME_API_KEY=...
```

Then, with no API calls:

```
# Enzyme vs finite differences, tuning and scores for both seeds (~1 min)
julia --project=julia julia/idea2/check_harness.jl channels 64

# the whole loop with a fake model (~5 min); delete its folder afterwards
python/.venv/bin/python python/idea2/search.py --model mock --iterations 4 \
    --train 1 2 --val 5 6 --test 1 2 --name mock-test
rm -r results/idea2/mock-test
```

### Step 1. Housekeeping

Done: ILU(0) removed from the docs and the `baselines.py` docstring (the baseline sweep uses
symmetric Gauss–Seidel-PCG, because SciPy's ILU never converged), and `idea1_runs.md` now
says history feedback shows the last 10 earlier θ (`HISTORY_LEN` in
`python/idea1/textgrad_step.py`).

### Steps 2–3. Kimi pilots

History: `pilot-…` (thinking on, no code), `pilot2-…` (after the reply-format fix: precond
worked; solver 4/5 failed because Enzyme cannot differentiate `inv`/`lu`/`eigen`),
`pilot3-…` (with `prepare`, but the first wording of the rule made Kimi drop the exact
coarse solve; precond test 2.505), `pilot4-…` (rule fixed; see the results log). The
harness now has an optional `prepare(P)` for that (see `docs/idea2_changes.md`). First
check it, free and without the LLM:

```
julia --project=julia julia/idea2/check_harness.jl channels 64
python/.venv/bin/python python/idea2/search.py --model mock --iterations 4 \
    --train 1 2 --val 5 6 --test 1 2 --name mock-test
rm -r results/idea2/mock-test
```

Then the pilots:

```
python/.venv/bin/python python/idea2/search.py --family channels --N 64 \
    --frame precond --mode ours --model kimi-k2.6:nothink --iterations 5 \
    --name pilot4-channels64-precond-ours
```

and the same with `--frame solver --name pilot4-channels64-solver-ours`. Then read
`results/idea2/<name>/candidates.jsonl` (or use the quick check under "When a run
finishes"): do the programs compile, run and tune? Which stage fails, and with what error?
If the LLM keeps breaking the same rule (branching on θ, expensive setup, wrong interface),
fix the prompt in `python/idea2/prompts.py` before Phase 1. Pilot folders don't need to be
committed. **Done when** most candidates evaluate without failing.

### Step 4. Full baseline sweep

`python/baselines.py` currently runs diffusion at N = 128 with 1 test instance per family
(`run_diffusion(N=128, n_inst=1)`) and Helmholtz with 2 (`run_helmholtz(n_inst=2)`). Change
these to run every diffusion family at N = 64 and 128 on all 16 test instances, and
Helmholtz on all 8 (or add command-line options), then:

```
cd python && python3 baselines.py diffusion helmholtz && python3 figures.py && cd ..
git add results/baselines* && git commit -m "Idea 2: full baseline sweep"
```

This uses the dataset-generation Python (numpy, scipy, pyamg, h5py), not the TextGrad venv.
Before comparing with search results, note that the baselines use SciPy solvers with a cap of
5,000 iterations, while the search scores in Julia (flexible CG, cap 500, extrapolated past
the cap): compare at the same cap, or score the baselines in the Julia harness (step 15 does
this for symmetric Gauss–Seidel and AMG).

### Steps 5, 7, 9. Phase 1 runs (Kimi)

Step 5 has been run three times as the score changed: round 1 (2026-11-17, iterations
only) is in `results/idea2/iteration-score/`, round 2 (2026-11-19, work without `prepare`)
in `results/idea2/work-score-no-prepare/`; both were rescored on the full score
(`test_rescored.json`). **Round 3** uses the full score (prepare + setup + iterations ×
(1 + cost)) and **5 repeats per mode** (decided at the step 8 checkpoint, 2026-11-22: with 3
repeats the spread within a mode was larger than the gaps between modes). Run it in three
terminals, one per mode, each looping over r = 1…5 (about 12–15 h and $8–12 in total), or in
six (each mode split into r = 1…3 and r = 4…5) to finish in about half the time. Running
one terminal per mode keeps the modes balanced if the runs are interrupted.

Step 5 (9 runs, one after another):

```
for mode in llm_only score_only ours; do for r in 1 2 3; do
  caffeinate -i python/.venv/bin/python python/idea2/search.py --family channels --N 64 \
      --frame precond --mode $mode --model kimi-k2.6:nothink --iterations 20 \
      --name channels64-precond-$mode-r$r
done; done
```

Step 7: the same with `--frame solver` and `--name channels64-solver-$mode-r$r`.
Step 9: the same loop over `--family` (`inclusions barriers lognormal_exponential
lognormal_gaussian`) and both frames; run two or three families at once in separate
terminals.

- A `--name` that already has results is refused, so an interrupted run must be rerun under
  a new name, or its folder deleted first.
- Add a row to the **Run log** as each run finishes, and commit its folder (see "When a run
  finishes").

### Step 6. Summary script

`python/idea2/summarize.py`, reading `candidates.jsonl` and `test.json` from any number of run
folders, should produce:
- **final quality:** test iterations vs contrast for each run's best program, with the
  starting program and the baselines on the same plot;
- **search efficiency:** best validation score after each LLM call, by mode;
- **reliability:** fraction of candidates failing at each stage (no code, compile, crash,
  timeout, empty answer);
- **use of the report** (`ours` only): how often the next program acts on it, e.g. widens
  the bound of a parameter flagged as stuck, or drops one flagged as having no effect;
- **cost:** LLM calls, tokens and dollars per run.

### Step 8. Checkpoint

Run the summary script on the 18 `channels` runs. If the three modes clearly differ (test
iterations, or best validation score per call), expand to step 9; if not, discuss before
spending more. Either way, record the answer in the Results log.

**Outcome (2026-11-27): step 9 is skipped.** On `channels` the three modes do not differ
significantly in either frame (precond, 5 repeats: `ours` 2.70, `llm_only` 2.78,
`score_only` 2.80, permutation p = 0.44–0.87; solver, 3 repeats: p = 0.50–0.80). With this
run-to-run spread, a difference of 0.1 would need roughly 60 runs per mode to confirm, and
repeating the comparison on four more families would cost about $65 of the remaining ~$62
of Kimi credit. The budget goes to the stronger model (steps 11–13) instead. A
precond-only version of step 9 (36 runs, ~$22) remains possible if the paper needs breadth.

### Step 10. Ablation

Rerun `ours` with one part of the gradient report removed at a time (sensitivities, bound
flags, per-contrast losses), 3 repeats each, on `channels` + `precond`. Needs a small option
in `prompts.py` (and `search.py`) to drop each part.

### Step 11. Prime Intellect engine

Add an engine next to `KimiEngine` in `python/idea1/llm.py` for Prime Intellect's
OpenAI-compatible API (base URL above, key `PRIME_API_KEY`), with the reasoning effort as an
option, and make `get_engine` pick it by model name (e.g. a `prime:` prefix). Reuse the same
streaming and retry code as `KimiEngine`, and record tokens the same way so costs can be
computed. Test it with a single call before step 12.

### Step 12. Stronger-model pilot (done)

Model chosen in decision 4 (Claude Sonnet 5.5, after a one-call test of it and Gemini 4
Carbon with `python/idea2/test_model.py`). One 5-call run on `channels` + `precond` in `ours`:
`pilot-sonnet-channels64-precond-ours` (run log).

### Step 13. Phase 1a with Sonnet 5.5 (done)

Step 5's round-3 setup with `--model prime:anthropic/claude-sonnet-5.5:medium`, names ending
`-sonnet-r$r`, three terminals (one per mode), ~1.5 h and $7.34 in total. Summary:
`results/idea2/summary-precond-sonnet/summary.md`; results in the Results log.

### Step 13b. Exploratory prompt with Sonnet 5.5 (done; results in the Results log)

**Why.** In step 13 all three modes reached ≈ 2.38 on validation within 5 calls and then
barely moved, and almost every best program is the same design (two-level, 4 × 4
aggregation, exact coarse solve). Once every mode has that design there is little left for
feedback to change. The gradient report also had little to say: tuning had already
converged in about half of the `ours` reports (Sonnet copies the tuned values back into
THETA0), and parameters were rarely flagged. When the report did flag a parameter stuck at
a bound, Sonnet widened it every time (15/15), so it reads the report when there is
something to read.

**What `--explore` changes** (details in `docs/idea2_changes.md`, round 5; off by default):
1. An exploration rule in the system prompt (every mode): when recent attempts improved the
   score little, try a substantially different idea instead of another small change, and
   expose the new design's continuous choices as θ with honest ranges.
2. A blend rule in the system prompt (every mode): where unsure between two components,
   include both, z = α·A + (1 − α)·B with α ∈ [0, 1] in θ (or per-level / per-region
   weights), so that tuning makes the structural choice and a weight ending at 0 or 1 says
   which component to keep. This is the idea behind differentiable architecture search,
   and it fits Part B's "structure from the LLM, numbers from derivatives".
3. A note in the gradient report (`ours` only) when tuning has converged: "the numbers are
   already near their best for this design; further gains must come from changing the
   structure".

**Hypotheses.** (a) Programs become more varied and expose more uncertain parameters, so the
report flags more (more parameters stuck at bounds, blend weights at 0 or 1, "converged"
notes). (b) If the report is what helps, `ours` should then separate from `score_only` and
`llm_only`, which it did not in step 13. (c) The average score may drop a little, since
calls spent exploring are not spent refining.

**What to compare** (with `summarize.py`, against step 13): mean best test score per mode
and the permutation tests; the report-usage table (how often flags appear and are acted on);
how many distinct designs the runs end on; the search-efficiency curve (does exploring delay
or extend progress?).

**Limitation.** The three changes come as one package, so a positive result says the package
helps, not which part. The code keeps them separate (`EXPLORE_RULE`, `BLEND_RULE`,
`_tuning_converged` in `prompts.py`), so an ablation is easy if the result is worth it.

**Not done (yet).** Reporting where the solver struggles (error by region and contrast; not a
gradient with respect to θ, and Enzyme's sensitivity to the coefficient field would miss
`prepare`), and changing the search (several variants per call, or editing a non-best
program; this changes the search for every mode and the number of programs per call).

**Commands.** Pilot first (~$0.05), and check that Sonnet tries new designs and that the
report flags parameters:
```
python/.venv/bin/python python/idea2/search.py --family channels --N 64 \
    --frame precond --mode ours --model prime:anthropic/claude-sonnet-5.5:medium \
    --iterations 5 --explore --name pilot-sonnet-explore-channels64-precond-ours
```
Then three terminals, one per mode (`ours` shown; swap in `score_only` and `llm_only` in both
`--mode` and `--name`), ~1.5–3 h and ~$3–5:
```
for r in 1 2 3 4 5; do
  caffeinate -i python/.venv/bin/python python/idea2/search.py --family channels --N 64 \
      --frame precond --mode ours --model prime:anthropic/claude-sonnet-5.5:medium \
      --iterations 20 --explore --name channels64-precond-ours-sonnet-explore-r$r
done
```
Summary afterwards:
```
python/.venv/bin/python python/idea2/summarize.py results/idea2/channels64-precond-*-sonnet-explore-r* \
    --out results/idea2/summary-precond-sonnet-explore
```

### Steps 14–16. Phase 2

- **14, work counting:** done in the harness after step 5 showed the iteration score being
  gamed (see `docs/idea2_changes.md`): score = mean log10 of iterations × (1 + cost of one
  `precond!`/`step!` in matvecs), and programs above 50 matvecs are rejected. Still to do:
  the same units for the Python baselines.
- **15, strong seeds:** a symmetric Gauss–Seidel and a two-level smoothed-aggregation AMG preconditioner in
  `julia/idea2/seeds/`, written within the rules (θ = smooth knobs such as smoothing
  weights; discrete choices fixed in `setup`). Check that their iteration counts match the
  Python baselines. `search.py` chooses the seed from `SEEDS`; add a `--seed` option to pick
  a file.
- **16, runs:** the best mode from Phase 1 with Astra at medium reasoning, 30–40 calls per
  run, from the strong seeds and from the simple ones.

Success means fewer iterations than AMG-preconditioned CG on the test split at equal or lower
total work, especially at high contrast.

### Step 17. Generalization at N = 128

`search.py` has no test-only mode. Write a small script that starts `julia/idea2/server.jl`
with `N = 128` and sends the `test` command for each best program (code and θ from its
`test.json` and `candidates.jsonl`), and compare with AMG-PCG at N = 128.

### Step 18. Helmholtz (stretch)

Only if Phase 2 goes well: a GMRES outer loop instead of CG, complex arithmetic in the
harness (check that Enzyme handles it), and a matching training loss. See `idea2.md`.

**Built (2026-12-02, Alaina)**; code changes in `docs/idea2_changes.md`, round 6. Checks, in
order (all free, logs in `results/idea2/`): `check_complex_enzyme.jl` (go/no-go),
`check_helmholtz.jl`, `diagnose_helmholtz.jl` and `diagnose_helmholtz_mg.jl` (how the
NaN and the multigrid failure were found), `sweep_helmholtz_mg.jl` (seed settings), a mock
search, `--seed-only` tuning, and `helmholtz_baselines.jl`. Runs, unattended, one at a time:

```
ROUNDS="1" caffeinate -is bash julia/idea2/run_helmholtz_overnight.sh 2>&1 | tee -a results/idea2/helmholtz-overnight.log
```

Settings: `helmholtz_inclusions`, Sonnet 5.5 medium, 15 calls, `--explore`, training on 2, 4,
8 and 16 wavelengths (`--levels 2,4,8,16`, m = 20), test on all of 2–32 with
`--maxit 1000 --timeout 1500` (at 32 wavelengths even the exact shifted Laplacian needs more
than 500 iterations; full tuning at 16 wavelengths can take over 15 minutes). The script
rescores every finished run alone at the end:
`results/idea2/baselines-work/helmholtz_inclusions-runs.md`. Round 1 took 3.3 h.

### Step A1. Part A step-length correction

Keep the LLM's direction and replace its length, either (1) rescaling each step,
θ_{t+1} = θ_t + β_t d_t, with β_t estimated from how far earlier steps overshot, or (2) a
short line search along d_t with 2–3 extra loss evaluations. Test the line-search version
first on the saved proposals in `results/idea1/mainA-*` (no API calls); the rescaling
version needs new runs on the 20-problem subset with history feedback. Compare at equal loss
evaluations with uncorrected TextGrad and random search (`results/idea1/dfo`).

**Professor's suggestion (2026-11-30).** Use the paired data (text gradients and the exact
Julia gradients) to *learn* a correction that can be applied to new text gradients, so the
overshooting is fixed generally, including for non-numerical (text) problems where no exact
gradient exists.

**What the saved data already shows** (all 7,605 scored TextGrad proposals in
`results/idea1/*/steps.jsonl`, no new runs; `best_alpha` is the best multiple of the LLM's own
step along its direction, from an exact line search):
- The LLM's step length is not too long on average but very noisy: among proposals whose
  direction goes downhill, the median best multiple is 0.98 (log10 −0.01), the middle half
  lies between 0.49× and 1.9×, and only 51% are within a factor 2 of right. About 36–43% are
  too long and 32–45% too short, depending on the run.
- 25% of proposals point uphill (no positive multiple helps), and 44% raise the loss as
  proposed; a line search along the same direction would never raise it.
- The length error is predictable from the step's size relative to the parameters: the
  correlation between log(|d|/|θ|) and log(best multiple) is −0.55 (big relative steps
  overshoot, small ones undershoot). The LLM's earlier steps help less (correlation between
  consecutive best multiples 0.26). Simple features of the feedback text do not predict it
  (|correlation| ≤ 0.08 for length, hedging or emphatic words), and nothing tried predicts
  whether a direction is uphill.
- So in the midterm's "overshoot" figure, which counted uphill steps as overshooting, much of
  the effect is wrong directions and noisy lengths rather than steps that are too long. A
  single constant shrink cannot fix noise in both directions; per-step corrections can.

**Offline result (2026-11-30, `python/idea1/stepsize.py`, 7,606 TextGrad proposals, 7
families; gain = loss decrease as a fraction of the best multiple on the grid; learned rows
fitted leave-one-family-out):**

| Correction | Loss evaluations per step | Mean gain | Median gain | Loss went up |
|---|---|---|---|---|
| none (LLM's own step) | 1 | 0.23 | 0.17 | 44% |
| constant rescaling (learned: β = 0.5 for every held-out family) | 1 | 0.29 | 0.26 | 37% |
| calibrated from relative step size | 1 | 0.24 | 0.25 | 44% |
| accept / reject (stay put if the loss goes up) | 1 | 0.41 | 0.17 | 0% |
| calibrated + accept | 1 | 0.40 | 0.25 | 0% |
| backtracking (≤ 3) | ≤ 3 | 0.52 | 0.56 | 0% |
| 3-point line search {½, 1, 2} | 3 | 0.56 | 0.81 | 0% |
| 5-point line search | 5 | 0.66 | 1.00 | 0% |
| best multiple on the grid | 11 | 0.74 | 1.00 | 0% |

- **The learned corrections transfer but help little.** Fitted on the other families, the
  same numbers come out for every held-out family (β = 0.5; calibration slope −0.29 to
  −0.33: big relative steps should be shortened), so the bias they capture is real and
  general; but it is small next to the noise. The calibration improves the typical step
  (median gain 0.17 → 0.25) and not the average (0.23 → 0.24).
- **What helps is checking the step, which needs only loss values.** Rejecting steps that
  raise the loss (no extra cost, since the loss of a proposal is computed anyway) takes the
  mean gain from 0.23 to 0.41 and removes all loss increases; 3 extra evaluations along the
  LLM's direction reach 0.52–0.56, and 5 reach 0.66, close to the best on the grid (0.74).
  So the LLM's directions carry most of the value and its lengths are the problem, and the
  fix is cheap verification rather than a learned mapping.
- **For the professor's question:** from these paired data, the systematic part of the
  text-gradient error that can be learned and transferred is small (halve the step; shorten
  big relative steps); the larger part is step-to-step noise that no feature tried predicts.
  The corrections that work (accept/reject, backtracking, short line search) use only loss
  values, so they apply as they are to text tasks with a score.
- Note: 1,042 proposals start from θ ≈ 0 (zero starting points), where |d|/|θ| is meaningless;
  the calibration uses α = 1 there.

**Plan (offline first, free).**
1. `julia --project=julia julia/idea1/step_grid.jl`: evaluates f(θ + α d) for every saved
   proposal on α ∈ {0, 1/64, …, 1, 2, 4, 8} → `results/idea1/stepsize/grid.jsonl`.
2. `python/.venv/bin/python python/idea1/stepsize.py`: compares, at the loss evaluations each
   needs, no correction, a constant rescaling, accept/reject, a learned calibration from the
   relative step size (+ accept), backtracking, 3- and 5-point line searches, and the best α
   on the grid. Learned corrections are fitted leave-one-family-out (fitted on other problem
   families, applied to a new one), which is the professor's "learn on paired data, apply to
   new tasks" test in its numerical form. Writes `results/idea1/stepsize/summary-textgrad.md`.
3. **Stage 3 (set up 2026-11-30):** apply the corrections inside TextGrad runs and compare
   whole trajectories. `python/idea1/run.py --step-rule {none, accept, backtrack3, search3}`
   keeps the LLM's direction and decides the length from loss values (accept: no extra
   evaluations; backtrack3: up to 2 extra; search3: 2 extra); a rejected or shortened
   proposal stays in the history the LLM sees, and every row records the multiplier used and
   the loss evaluations so far. Stage `steprules` in `plan.py`: the 20-problem subset,
   history feedback, Kimi K2.6 without thinking, 20 steps (uncorrected comparison: the first
   20 steps of `long`). `python/idea1/compare_step_rules.py` scores the runs by the best loss
   seen, as the normalized gap to f*, at equal loss evaluations and at equal LLM steps,
   against uncorrected TextGrad and the DFO baselines (→ `results/idea1/stepsize/step-rules.md`).
   Uncorrected TextGrad on these problems (from `long`): median log10 gap −0.18 / −0.25 / −0.35
   after 10 / 20 / 30 evaluations, against (1+1)-ES −0.23 / −0.38 / −0.53 and Nelder–Mead
   −0.01 / −0.12 / −0.25.

   **Result (2026-11-30; 20 problems, one run per rule, 20 LLM steps; $20.83 for the three
   rules):** median log10 gap (lower is better)

   | Method | 10 evals | 20 evals | 30 evals | 60 evals | 10 LLM steps | 20 LLM steps |
   |---|---|---|---|---|---|---|
   | TextGrad, uncorrected (from `long`) | −0.18 | −0.25 | −0.35 | (30 steps: −0.35) | −0.18 | −0.25 |
   | + accept (no extra evaluations) | −0.13 | −0.31 | – | – | −0.13 | −0.31 |
   | + backtrack3 (≈ 44 evaluations in 20 steps) | −0.19 | −0.37 | −0.39 | −0.40 | −0.33 | −0.40 |
   | + search3 (60 evaluations in 20 steps) | −0.12 | −0.17 | −0.27 | −0.45 | −0.27 | −0.45 |
   | (1+1)-ES | −0.23 | −0.38 | −0.53 | −0.83 | – | – |
   | Nelder–Mead | −0.01 | −0.12 | −0.25 | −0.53 | – | – |

   - **Per LLM call, every rule helps.** After 20 steps the corrected runs beat uncorrected
     TextGrad on 12–13 of the 20 problems (accept 13/7, backtrack3 12/8, search3 13/5 with 2
     ties); search3 leaves about 1.6× less of the gap (median −0.45 vs −0.25, mean paired
     difference −0.20 log10, sign test p = 0.10). With one run per problem none of this is
     significant on its own, but the direction agrees with the offline analysis.
   - **Per loss evaluation, they do not.** At equal evaluations the gains disappear (paired
     mean differences ≈ 0), because the extra evaluations cost as much as they gain; accept,
     which needs no extra evaluations, is the exception (13 of 20 better at 20 evaluations,
     mean −0.10).
   - **The derivative-free baselines stay ahead at equal evaluations** ((1+1)-ES −0.38 at 20
     and −0.83 at 60 evaluations, against −0.45 for the best TextGrad variant at 60).
   - **Smaller than the offline one-step gains.** Accept rejects 67% of proposals, so many
     steps make no progress; search3 takes the double step in 23% of steps, consistent with
     Kimi's good directions often being too short.
   - So the corrections make TextGrad more efficient per LLM call (the expensive part in
     practice) at no or small extra cost, but do not make it competitive with classical
     derivative-free methods on these small numerical problems when loss evaluations are
     what is counted.

   **What this means, and what it does not.** The takeaway is not "halve the step". The
   paired data show that no rule which ignores the loss can set the length well: the best
   learned mapping (from |d|/|θ|) explains only ~20% of the variation in the right length
   (correlation −0.45), text features explain nothing, and the learned rescaling recovers
   almost nothing (one-step gain 0.23 → 0.29 of a possible 0.74). The rest of the LLM's length
   error is step-to-step noise, which only measuring the loss along its direction tracks. So
   the principled answer is to set the length from a measured model of the loss along the
   LLM's direction. The fixed rules tested above (accept, backtrack3, search3) are crude
   versions of that; the next tries make it explicit.

4. **Next tries (not yet run):**
   - **`parabola`: quadratic model along the LLM's direction.** Evaluate f at θ + ½d and
     θ + d (f(θ) is known), fit a parabola in α, and step to its minimum, keeping the best
     point seen if the fit is not convex or the vertex is worse (classical line-search
     interpolation; 2–3 loss evaluations). Offline on the saved proposals (vertex snapped to
     the grid), it reaches a mean one-step gain of 0.68 with 3 evaluations, against 0.56 for
     search3 and 0.66 for a 5-point search (best possible 0.74); fitting through θ, θ + d and
     θ + 2d gives 0.66.
   - **`adaptive`: success-based step multiplier (1/5 success rule).** Take
     θ + β_t d_t with β_t increased after a step that lowers the loss and decreased after one
     that does not, targeting a fixed success rate (as in the (1+1)-ES, which is what beats
     TextGrad at equal evaluations). No extra evaluations: the LLM supplies directions and the
     measured success rate sets the length. Needs trajectory runs (β depends on the whole run).
   - Plan: add both as `--step-rule` options in `python/idea1/run.py`, run the `steprules`
     stage once each (~$7 and ~1.5 h each, two terminals in parallel, ~$14 in total of the
     ~$41 Kimi credit left), and compare with `compare_step_rules.py` as above.
   - **Proposed extension to text tasks (not planned to run):** ask the LLM to also predict
     the loss after its step and use the ratio of actual to predicted improvement to grow or
     shrink the allowed step (the trust-region rule), where for text the "step" is the size of
     the edit. It needs only a score, and it also measures whether the LLM's predictions are
     calibrated.

   Commands used for stage 3 (free mock test first, then one terminal per rule; ~$6–7 and
   ~1.5 h each, in parallel):
   ```
   python/.venv/bin/python python/idea1/run.py --stage steprules --step-rule backtrack3 --mock --limit 2 --name steprule-test
   python/.venv/bin/python python/idea1/run.py --stage steprules --step-rule accept --name steprule-accept
   python/.venv/bin/python python/idea1/run.py --stage steprules --step-rule backtrack3 --name steprule-backtrack3
   python/.venv/bin/python python/idea1/run.py --stage steprules --step-rule search3 --name steprule-search3
   python/.venv/bin/python python/idea1/compare_step_rules.py results/idea1/long \
       results/idea1/steprule-accept results/idea1/steprule-backtrack3 results/idea1/steprule-search3
   ```

**Toward text problems (professor's broader point).** For text there is no α to rescale, so
the transferable parts are: (a) accept/reject and backtracking need only loss values, so
they apply to any task with a score; (b) a "relative step size" for text is the size of the
edit (e.g. fraction of the prompt changed), so a calibration learned here (big relative edits
overshoot) suggests a cap on edit size, which is what DLPO's "textual learning rate" sets by
hand; (c) learning to predict a proposal's quality from its text would be the most general
mapping, but simple text features carry no signal here; text embeddings would be the next
thing to try. Prior work controls how much a prompt changes per step (DLPO: textual learning
rate, decay, momentum) or reuses past prompts (TSGD-M: sampling-based momentum), but none
measures step length against exact gradients or learns the correction from paired data,
which is what this dataset allows.

### Steps A2–A3. Optional Part A runs

- **A2:** a `blackbox` feedback mode (history shown, code hidden) does not exist yet: add it
  to `FEEDBACK_MODES` and the prompt in `python/idea1/textgrad_step.py`, then run the
  20-problem subset with `kimi-k2.6:nothink`. Tells us whether the LLM's edge at large n
  comes from the code or the history.
- **A3:** `python/idea1/run.py --stage models-k3`-style run with the step 11 Astra model
  (add a `models-astra` stage to `python/idea1/plan.py`).

## When a run finishes

Quick check of one run (until the summary script exists):

```
python3 - results/idea2/channels64-precond-ours-r1 <<'EOF'
import json, sys
d = sys.argv[1]
rows = [json.loads(l) for l in open(f"{d}/candidates.jsonl")]
test = json.load(open(f"{d}/test.json"))
failed = sum(1 for r in rows[1:] if not r["eval"].get("ok"))
print("calls", rows[-1].get("calls"), "| failed candidates", failed, "of", len(rows) - 1)
print("validation score: seed", round(rows[0]["score"], 3), "-> best", round(min(r["score"] for r in rows), 3))
print("test score: seed", test["start"].get("score"), "-> best", test["best"].get("score"))
print("tokens in/out", rows[-1].get("prompt_tokens"), rows[-1].get("completion_tokens"))
EOF
```

Add a row to the Run log, then commit the folder:

```
git add results/idea2/channels64-precond-ours-r1
git commit -m "Idea 2 results: channels64-precond-ours-r1"
git pull --rebase && git push
```

Commit every finished Phase 1 or Phase 2 run with the code it ran on (`config.json` records
the commit); pilots and failed runs can stay local.

## Results so far (draft)

A summary of what the runs above show, for the Idea 2 section of the report. Numbers are
from the Results log; the tables come from `python/idea2/summarize.py`
(`results/idea2/summary-*/summary.md`). This is an outline of findings, not report prose.

**Setup in one line.** Kimi K2.6 (no thinking) writes a preconditioner (inside flexible CG)
or a whole iterative solver for 2D high-contrast diffusion (`channels`, N = 64); Enzyme tunes
its numbers θ; three feedback modes differ only in what the LLM sees afterwards (`llm_only`:
scores; `score_only`: scores + tuned θ; `ours`: also the gradient report). 20 LLM calls per
run; best program chosen on validation instances, reported on 16 test instances at all 9
contrast levels.

**Finding 1: the objective has to count all the work, or the search games it.**
- Scored by iterations alone (round 1), every run "improved" a lot (test 2.71 → 0.73–1.96),
  but by building dense multilevel coarse spaces whose iterations cost 15× to 24,000× the
  starting program's. Every best program was slower than the tuned starting program in
  wall-clock time (1.7–190×).
- Scored by iterations × cost per iteration (round 2), the search moved the work into
  `prepare` instead (factorisations computed once per problem, not counted): e.g. 0.13× the
  starting program's counted work at 2× its wall-clock time.
- Counting prepare + setup + iterations × (1 + cost), measured in matrix–vector products,
  closes both. Rescored this way, all 9 round-1 programs are worse than the starting
  program (3.58–5.98 vs 3.28), as are 2 of the 9 round-2 programs.
- Point for the paper: an LLM search over program structure needs a cost model of the
  whole solve; iteration counts are the usual metric for preconditioners and are not safe
  here.

**Finding 2: under the full score, every run finds a real improvement; `ours` is ahead but
not significantly.** Precond, 5 repeats (round 3), test work score (tuned start ≈ 3.28):

| Mode | Mean best (SD) | Ranks of 15 |
|---|---|---|
| `ours` | 2.70 (0.15) | 2, 4, 6, 8, 10 |
| `llm_only` | 2.78 (0.22) | 3, 5, 7, 13, 15 |
| `score_only` | 2.80 (0.25) | 1, 9, 11, 12, 14 |

- All 15 best programs do less work than the tuned starting program (1.7–8×), and their
  iterations grow far less with contrast: median iterations from contrast 10⁰ to 10⁸ go
  from 13–116 to 16–359 (at most 4×), against 148 → 9,623 for the tuned starting program.
- `ours` has the best mean, the smallest spread, and the best validation score after 5,
  10, 15 and 20 calls; the gap (≈0.1, about 1.2× less work) is not significant
  (p = 0.44 vs `score_only`, 0.49 vs `llm_only`).
- Solver frame (3 repeats): small gains for all modes (best run 2.6× less work), many
  best programs fail to generalise from validation to test, and no mode difference
  (p = 0.50–0.80). Without a Krylov method around it, the solver frame is much harder.

**Finding 3: the LLM acts on the gradient report.** `score_only` computes the same report
but does not show it, so it is a natural control. Round 3 (precond):
- a parameter stuck at a bound gets its bound widened 62% (8/13) vs 3% (1/31);
- a parameter with no effect is removed 92% (11/12) vs 50% (8/16) (normal turnover of
  unflagged parameters: 33% vs 38%);
- 28% of `ours` replies cite the report vs 4%.
In earlier rounds (other scores) Kimi already pruned no-effect parameters (pooled 78% vs
40%) but did not widen stuck bounds (18% vs 13%).

**Interpretation to discuss.** The report reliably changes what the LLM does, but on this
problem that turns into at most a small gain in what it finds. Possible reasons: the tuned θ
alone (in `score_only`) already carries much of the information; most of the gain comes
from structural changes the report says nothing about; or a stronger model would use the
report better (steps 11–13 tested this: Sonnet acts on every flag, but the flags are rare;
see finding 4).

**Finding 4: a stronger model finds much better programs, but the modes still do not
differ.** Claude Sonnet 5.5 in the same setup (step 13): mean best test score 2.42–2.44 in
every mode (Kimi 2.70–2.80), about 1.9× less work; all 15 runs beat the tuned seed 5–16×,
with real time matching the work score (0.07–0.18× the seed's time); 14 of 15 score below
AMG-PCG on Artemis's N = 64 table (2.565; on par once AMG is counted by operations). The
modes are identical (p ≥ 0.63): every run settles on the same design within ~5 calls. When
the report flags a parameter stuck at a bound, Sonnet widens it every time (15/15), but it
rarely flags anything, and tuning has often already converged. Step 13b tests whether asking
for exploration gives the report more to do.

**Finding 5: asking for exploration changes behaviour, not results.** With `--explore`
(step 13b) Sonnet used blend weights in 81 of 300 programs (1 before), tried smoothed
prolongations more often, and dropped 62% of the parameters the report called useless; but
every mode again reached 2.41–2.45 on test (p ≥ 0.32). On this problem the feedback changes
what the LLM does without changing what it finds; with ≈ 20 calls, every mode reaches the
same two-level aggregation design, which is about level with AMG at N = 64. A setting with
more headroom (N = 128, where AMG wins, or a harder family) is where a difference could
still show.

**Practical notes.** Enzyme cannot differentiate LAPACK factorisations (`inv`, `lu`,
`eigen`), so programs get an optional `prepare(P)` that runs outside AD; Kimi without
thinking drafts many versions of a program in one reply unless told not to; one BLAS
thread is needed for a stable cost measurement. Cost: about $0.60 per precond run and
$1.20 per solver run with Kimi (20 calls).

**Still open.** The exploratory prompt (step 13b); Sonnet's best programs at N = 128 against
AMG (Artemis's `score_baselines.jl`); baselines for the other families. Done since this
draft was first written: baselines in work units at N = 64 and 128 for `channels` (steps 4
and 14, Artemis) and the stronger model (steps 11–13).

## Run log

One row per finished run. Scores are mean log10 iterations (lower is better). Cost: Kimi at
$0.95 / $4 per million input / output tokens; Astra at Prime Intellect's listed price.

| Run name | Step | Who | Calls | Failed candidates | Validation score (seed → best) | Test score (seed → best) | Tokens in / out | Cost | Notes |
|---|---|---|---|---|---|---|---|---|---|
| pilot-amg-channels128-precond-ours | 16 (pilot, Kimi) | Artemis | 5 | 3 (1 loading the code: `SparseMatrixCSC`; 2 cost check, one a BoundsError) | 2.614 → 2.614 | 2.637 → 2.638 (seed kept) | 23.4k / 21.5k | ~$0.11 | AMG seed, N = 128, `--m 10`; best try halved iterations at 10⁸ but cost 41 matvecs per iteration |
| pilot-amg-channels128-precond-ours-sonnet | 16 (pilot, Sonnet 5.5 medium) | Artemis | 5 | 0 | 2.630 → 2.415 | 2.636 → 2.432 (2.429 in `score_baselines.jl`) | 30.1k / 19.5k | ~$0.26 | AMG seed, N = 128, `--m 10`; best from call 3. Call 2 made the gain: one forward SOR sweep before the coarse correction and one backward after (instead of symmetric sweeps both times), 17.5 → 11 matvecs per iteration; 27 iterations at 10⁸ on test (untuned seed 49). Calls 4–5 resubmitted call 3. Beats AMG-PCG (2.623) |
| pilot4-channels64-precond-ours | 2 | Alaina | 5 | 2 (timeout > 900 s; Cholesky of a non-SPD coarse matrix) | 2.559 → 1.829 | 2.714 → 2.031 | 13.0k / 36.3k | ~$0.16 | all programs: Cholesky coarse solve in `prepare` |
| pilot4-channels64-solver-ours | 3 | Alaina | 5 | 2 (mutating a NamedTuple; Cholesky of a non-SPD coarse matrix) | 3.397 → 2.470 | 3.452 → 2.562 | 14.0k / 94.9k | ~$0.39 | two replies hit the 32k output cap |
| pilot5-channels64-precond-ours | 5 (work score check) | Alaina | 5 | 2 (a bug caught at the cost check; one timeout > 900 s) | 3.143 → 2.710 | 3.296 → 2.783 (iterations only 2.714 → 1.518) | 18.8k / 65.6k | ~$0.28 | first run with the work score; best costs 18.4 matvecs per iteration |
| pilot-sonnet-channels64-precond-ours | 12 | Alaina | 5 | 1 (used SparseArrays' `rowvals`) | 3.135 → 2.330 | 3.275 → 2.383 (iterations only 2.714 → 1.544) | 15.5k / 8.9k | ~$0.12 | Claude Sonnet 5.5 (medium); ~45 s per iteration; all programs are two-level aggregation with an exact coarse solve, 4.8–6.0 matvecs per iteration, prepare 23–88; wall-clock 0.14× the seed's, matching its work (0.13×); no parameter was flagged by the report, so its use could not be tested |
| channels64-precond-llm_only-sonnet-r1 | 13 | Alaina | 20 | 1 (1 prepare) | 3.464 → 2.267 | 3.557 → 2.353 | 57.5k / 35.1k | $0.47 | Sonnet 5.5; best from iteration 19; prepare+setup 24, 3.5 per iteration; wall-clock 0.08× the seed's |
| channels64-precond-llm_only-sonnet-r2 | 13 | Alaina | 20 | 0 (none) | 3.452 → 2.330 | 3.545 → 2.451 | 60.6k / 35.2k | $0.47 | Sonnet 5.5; best from iteration 9; prepare+setup 67, 5.9 per iteration; wall-clock 0.07× the seed's |
| channels64-precond-llm_only-sonnet-r3 | 13 | Alaina | 20 | 0 (none) | 3.454 → 2.365 | 3.533 → 2.406 | 57.1k / 32.6k | $0.44 | Sonnet 5.5; best from iteration 19; prepare+setup 33, 6.2 per iteration; wall-clock 0.08× the seed's |
| channels64-precond-llm_only-sonnet-r4 | 13 | Alaina | 20 | 0 (none) | 3.458 → 2.347 | 3.533 → 2.378 | 60.5k / 37.5k | $0.50 | Sonnet 5.5; best from iteration 17; prepare+setup 23, 6.1 per iteration; wall-clock 0.08× the seed's |
| channels64-precond-llm_only-sonnet-r5 | 13 | Alaina | 20 | 0 (none) | 3.449 → 2.488 | 3.550 → 2.532 | 70.8k / 58.9k | $0.73 | Sonnet 5.5; best from iteration 8; prepare+setup 78, 5.8 per iteration; wall-clock 0.10× the seed's |
| channels64-precond-ours-sonnet-r1 | 13 | Alaina | 20 | 2 (1 prepare, 1 cost check) | 3.132 → 2.370 | 3.298 → 2.384 | 62.2k / 30.4k | $0.43 | Sonnet 5.5; best from iteration 14; prepare+setup 31, 4.9 per iteration; wall-clock 0.15× the seed's |
| channels64-precond-ours-sonnet-r2 | 13 | Alaina | 20 | 0 (none) | 3.132 → 2.336 | 3.289 → 2.410 | 66.3k / 33.3k | $0.47 | Sonnet 5.5; best from iteration 9; prepare+setup 22, 6.0 per iteration; wall-clock 0.14× the seed's |
| channels64-precond-ours-sonnet-r3 | 13 | Alaina | 20 | 0 (none) | 3.123 → 2.341 | 3.291 → 2.382 | 64.5k / 32.9k | $0.46 | Sonnet 5.5; best from iteration 13; prepare+setup 25, 6.2 per iteration; wall-clock 0.13× the seed's |
| channels64-precond-ours-sonnet-r4 | 13 | Alaina | 20 | 0 (none) | 3.114 → 2.338 | 3.293 → 2.592 | 71.2k / 35.0k | $0.49 | Sonnet 5.5; best from iteration 5; prepare+setup 35, 7.5 per iteration; wall-clock 0.17× the seed's |
| channels64-precond-ours-sonnet-r5 | 13 | Alaina | 20 | 0 (none) | 3.132 → 2.358 | 3.288 → 2.414 | 68.6k / 34.7k | $0.48 | Sonnet 5.5; best from iteration 15; prepare+setup 76, 5.2 per iteration; wall-clock 0.15× the seed's |
| channels64-precond-score_only-sonnet-r1 | 13 | Alaina | 20 | 0 (none) | 3.123 → 2.375 | 3.286 → 2.426 | 62.4k / 34.6k | $0.47 | Sonnet 5.5; best from iteration 13; prepare+setup 83, 5.2 per iteration; wall-clock 0.14× the seed's |
| channels64-precond-score_only-sonnet-r2 | 13 | Alaina | 20 | 0 (none) | 3.122 → 2.405 | 3.280 → 2.456 | 63.4k / 37.6k | $0.50 | Sonnet 5.5; best from iteration 5; prepare+setup 108, 4.9 per iteration; wall-clock 0.17× the seed's |
| channels64-precond-score_only-sonnet-r3 | 13 | Alaina | 20 | 0 (none) | 3.123 → 2.328 | 3.284 → 2.381 | 61.6k / 35.1k | $0.47 | Sonnet 5.5; best from iteration 17; prepare+setup 31, 5.9 per iteration; wall-clock 0.14× the seed's |
| channels64-precond-score_only-sonnet-r4 | 13 | Alaina | 20 | 0 (none) | 3.125 → 2.399 | 3.293 → 2.535 | 58.4k / 33.9k | $0.46 | Sonnet 5.5; best from iteration 17; prepare+setup 16, 4.8 per iteration; wall-clock 0.18× the seed's |
| channels64-precond-score_only-sonnet-r5 | 13 | Alaina | 20 | 0 (none) | 3.127 → 2.356 | 3.278 → 2.409 | 61.4k / 37.8k | $0.50 | Sonnet 5.5; best from iteration 12; prepare+setup 20, 6.2 per iteration; wall-clock 0.15× the seed's |
| channels64-precond-llm_only-sonnet-explore-r1 | 13b | Alaina | 20 | 0 (none) | 3.450 → 2.362 | 3.545 → 2.389 | 62.9k / 35.9k | $0.48 | Sonnet 5.5 with `--explore`; best from iteration 13; prepare+setup 67, 5.0 per iteration; wall-clock 0.09× the seed's |
| channels64-precond-llm_only-sonnet-explore-r2 | 13b | Alaina | 20 | 1 (1 prepare) | 3.461 → 2.432 | 3.536 → 2.459 | 70.3k / 43.1k | $0.57 | Sonnet 5.5 with `--explore`; best from iteration 12; prepare+setup 32, 6.2 per iteration; wall-clock 0.09× the seed's |
| channels64-precond-llm_only-sonnet-explore-r3 | 13b | Alaina | 20 | 1 (1 loading the code) | 3.469 → 2.362 | 3.525 → 2.381 | 67.3k / 39.2k | $0.53 | Sonnet 5.5 with `--explore`; best from iteration 12; prepare+setup 52, 4.6 per iteration; wall-clock 0.08× the seed's |
| channels64-precond-llm_only-sonnet-explore-r4 | 13b | Alaina | 20 | 0 (none) | 3.448 → 2.369 | 3.549 → 2.411 | 68.5k / 37.8k | $0.52 | Sonnet 5.5 with `--explore`; best from iteration 9; prepare+setup 43, 6.6 per iteration; wall-clock 0.08× the seed's |
| channels64-precond-llm_only-sonnet-explore-r5 | 13b | Alaina | 20 | 0 (none) | 3.445 → 2.361 | 3.532 → 2.424 | 67.1k / 41.5k | $0.55 | Sonnet 5.5 with `--explore`; best from iteration 17; prepare+setup 18, 4.3 per iteration; wall-clock 0.08× the seed's |
| channels64-precond-ours-sonnet-explore-r1 | 13b | Alaina | 20 | 0 (none) | 3.116 → 2.339 | 3.288 → 2.435 | 72.3k / 36.5k | $0.51 | Sonnet 5.5 with `--explore`; best from iteration 19; prepare+setup 73, 5.7 per iteration; wall-clock 0.15× the seed's |
| channels64-precond-ours-sonnet-explore-r2 | 13b | Alaina | 20 | 1 (1 prepare) | 3.133 → 2.343 | 3.313 → 2.453 | 74.6k / 40.1k | $0.55 | Sonnet 5.5 with `--explore`; best from iteration 16; prepare+setup 46, 6.1 per iteration; wall-clock 0.13× the seed's |
| channels64-precond-ours-sonnet-explore-r3 | 13b | Alaina | 20 | 1 (1 prepare) | 3.101 → 2.347 | 3.301 → 2.466 | 70.6k / 35.9k | $0.50 | Sonnet 5.5 with `--explore`; best from iteration 17; prepare+setup 57, 6.0 per iteration; wall-clock 0.13× the seed's |
| channels64-precond-ours-sonnet-explore-r4 | 13b | Alaina | 20 | 0 (none) | 3.118 → 2.336 | 3.316 → 2.435 | 72.0k / 34.3k | $0.49 | Sonnet 5.5 with `--explore`; best from iteration 19; prepare+setup 39, 6.1 per iteration; wall-clock 0.14× the seed's |
| channels64-precond-ours-sonnet-explore-r5 | 13b | Alaina | 20 | 0 (none) | 3.125 → 2.320 | 3.289 → 2.379 | 74.1k / 36.1k | $0.51 | Sonnet 5.5 with `--explore`; best from iteration 9; prepare+setup 75, 4.6 per iteration; wall-clock 0.12× the seed's |
| channels64-precond-score_only-sonnet-explore-r1 | 13b | Alaina | 20 | 0 (none) | 3.133 → 2.337 | 3.284 → 2.382 | 65.4k / 34.2k | $0.47 | Sonnet 5.5 with `--explore`; best from iteration 20; prepare+setup 23, 6.2 per iteration; wall-clock 0.14× the seed's |
| channels64-precond-score_only-sonnet-explore-r2 | 13b | Alaina | 20 | 0 (none) | 3.125 → 2.328 | 3.287 → 2.404 | 64.6k / 38.0k | $0.51 | Sonnet 5.5 with `--explore`; best from iteration 15; prepare+setup 31, 5.8 per iteration; wall-clock 0.13× the seed's |
| channels64-precond-score_only-sonnet-explore-r3 | 13b | Alaina | 20 | 0 (none) | 3.136 → 2.329 | 3.278 → 2.368 | 67.3k / 40.6k | $0.54 | Sonnet 5.5 with `--explore`; best from iteration 2; prepare+setup 29, 5.8 per iteration; wall-clock 0.14× the seed's |
| channels64-precond-score_only-sonnet-explore-r4 | 13b | Alaina | 20 | 0 (none) | 3.119 → 2.351 | 3.291 → 2.518 | 65.8k / 38.0k | $0.51 | Sonnet 5.5 with `--explore`; best from iteration 10; prepare+setup 19, 4.4 per iteration; wall-clock 0.17× the seed's |
| channels64-precond-score_only-sonnet-explore-r5 | 13b | Alaina | 20 | 0 (none) | 3.125 → 2.440 | 3.291 → 2.555 | 78.7k / 52.3k | $0.68 | Sonnet 5.5 with `--explore`; best from iteration 18; prepare+setup 80, 4.7 per iteration; wall-clock 0.17× the seed's |
| pilot-sonnet-explore-channels64-precond-ours | 13b | Alaina | 5 | 0 (none) | 3.112 → 2.392 | 3.294 → 2.490 | 17.1k / 9.1k | $0.12 | Sonnet 5.5 with `--explore`; best from iteration 5; prepare+setup 109, 5.0 per iteration; wall-clock 0.14× the seed's |
| channels64-precond-llm_only-r1 | 5 (round 3, full score) | Alaina | 20 | 5 (1 reading the reply, 1 prepare, 3 cost check) | 3.448 → 2.768 | 3.528 → 2.756 | 60.0k / 157.7k | $0.69 | best from iteration 8; prepare+setup 96, 5.8 per iteration |
| channels64-precond-llm_only-r2 | 5 (round 3, full score) | Alaina | 20 | 9 (8 cost check, 1 prepare) | 3.447 → 2.860 | 3.513 → 2.920 | 81.1k / 97.6k | $0.47 | best from iteration 3; prepare+setup 121, 3.9 per iteration |
| channels64-precond-llm_only-r3 | 5 (round 3, full score) | Alaina | 20 | 7 (3 prepare, 3 cost check, 1 reading the reply) | 3.441 → 2.588 | 3.523 → 2.619 | 71.4k / 229.1k | $0.98 | best from iteration 14; prepare+setup 45, 15.9 per iteration |
| channels64-precond-llm_only-r4 | 5 (round 3, full score) | Alaina | 20 | 3 (1 prepare, 2 cost check) | 3.458 → 3.046 | 3.530 → 3.077 | 52.8k / 94.6k | $0.43 | best from iteration 9; prepare+setup 33, 5.8 per iteration |
| channels64-precond-llm_only-r5 | 5 (round 3, full score) | Alaina | 20 | 6 (5 cost check, 1 prepare) | 3.423 → 2.580 | 3.550 → 2.523 | 61.7k / 101.7k | $0.47 | best from iteration 17; prepare+setup 35, 17.0 per iteration |
| channels64-precond-ours-r1 | 5 (round 3, full score) | Alaina | 20 | 6 (1 loading the code, 1 cost check, 2 prepare, 1 reading the reply, 1 running) | 3.140 → 2.841 | 3.291 → 2.843 | 55.0k / 294.4k | $1.23 | best from iteration 20; prepare+setup 341, 5.9 per iteration |
| channels64-precond-ours-r2 | 5 (round 3, full score) | Alaina | 20 | 6 (3 cost check, 2 prepare, 1 reading the reply) | 3.135 → 2.422 | 3.284 → 2.491 | 59.7k / 331.9k | $1.38 | best from iteration 5; prepare+setup 23, 9.3 per iteration |
| channels64-precond-ours-r3 | 5 (round 3, full score) | Alaina | 20 | 6 (5 prepare, 1 cost check) | 3.121 → 2.410 | 3.285 → 2.587 | 76.6k / 281.0k | $1.20 | best from iteration 14; prepare+setup 63, 6.4 per iteration |
| channels64-precond-ours-r4 | 5 (round 3, full score) | Alaina | 20 | 5 (3 cost check, 1 loading the code, 1 prepare) | 3.131 → 2.530 | 3.285 → 2.819 | 62.8k / 124.1k | $0.56 | best from iteration 7; prepare+setup 100, 8.2 per iteration |
| channels64-precond-ours-r5 | 5 (round 3, full score) | Alaina | 20 | 6 (5 cost check, 1 prepare) | 3.122 → 2.618 | 3.268 → 2.750 | 65.6k / 172.5k | $0.75 | best from iteration 8; prepare+setup 57, 13.1 per iteration |
| channels64-precond-score_only-r1 | 5 (round 3, full score) | Alaina | 20 | 6 (4 cost check, 2 prepare) | 3.121 → 2.323 | 3.296 → 2.389 | 54.1k / 278.0k | $1.16 | best from iteration 11; prepare+setup 36, 5.5 per iteration |
| channels64-precond-score_only-r2 | 5 (round 3, full score) | Alaina | 20 | 3 (1 reading the reply, 1 loading the code, 1 cost check) | 3.136 → 2.541 | 3.276 → 2.844 | 69.8k / 236.8k | $1.01 | best from iteration 13; prepare+setup 71, 15.2 per iteration |
| channels64-precond-score_only-r3 | 5 (round 3, full score) | Alaina | 20 | 5 (2 cost check, 1 running, 2 prepare) | 3.129 → 2.835 | 3.272 → 2.859 | 120.3k / 220.1k | $0.99 | best from iteration 6; prepare+setup 35, 25.7 per iteration |
| channels64-precond-score_only-r4 | 5 (round 3, full score) | Alaina | 20 | 8 (6 cost check, 1 prepare, 1 loading the code) | 3.114 → 2.996 | 3.296 → 3.064 | 61.5k / 133.0k | $0.59 | best from iteration 4; prepare+setup 509, 9.4 per iteration |
| channels64-precond-score_only-r5 | 5 (round 3, full score) | Alaina | 20 | 3 (1 prepare, 1 cost check, 1 reading the reply) | 3.116 → 2.661 | 3.292 → 2.841 | 73.2k / 231.9k | $1.00 | best from iteration 9; prepare+setup 34, 19.9 per iteration |
| channels64-solver-llm_only-r1 | 7 | Alaina | 20 | 10 (4 prepare, 6 cost check) | 3.526 → 3.504 | 3.559 → 3.630 | 40.2k / 294.8k | $1.22 | best from iteration 14; prepare 1026 + 4.4 per iteration; 79 of 144 test problems not converged (run as `channels64-llm_only-ours-r*`, renamed) |
| channels64-solver-llm_only-r2 | 7 | Alaina | 20 | 3 (3 cost check) | 3.519 → 3.247 | 3.556 → 3.216 | 63.9k / 131.6k | $0.59 | best from iteration 6; prepare 968 + 9.4 per iteration; 13 of 144 test problems not converged (run as `channels64-llm_only-ours-r*`, renamed) |
| channels64-solver-llm_only-r3 | 7 | Alaina | 20 | 12 (5 prepare, 6 cost check, 1 reading the reply) | 3.516 → 3.508 | 3.555 → 3.567 | 59.6k / 315.8k | $1.32 | best from iteration 6; prepare 2 + 1.4 per iteration; 144 of 144 test problems not converged (run as `channels64-llm_only-ours-r*`, renamed) |
| channels64-solver-ours-r1 | 7 | Alaina | 20 | 6 (5 cost check, 1 prepare) | 3.469 → 3.048 | 3.529 → 3.444 | 56.4k / 322.5k | $1.34 | best from iteration 11; prepare 32 + 20.2 per iteration; 42 of 144 test problems not converged |
| channels64-solver-ours-r2 | 7 | Alaina | 20 | 5 (3 cost check, 2 prepare) | 3.476 → 3.425 | 3.528 → 3.651 | 43.8k / 346.5k | $1.43 | best from iteration 15; prepare 178 + 5.0 per iteration; 95 of 144 test problems not converged |
| channels64-solver-ours-r3 | 7 | Alaina | 20 | 4 (2 prepare, 1 cost check, 1 tuning) | 3.469 → 2.895 | 3.523 → 3.114 | 49.2k / 282.9k | $1.18 | best from iteration 17; prepare 30 + 6.5 per iteration; 39 of 144 test problems not converged |
| channels64-solver-score_only-r1 | 7 | Alaina | 20 | 7 (5 cost check, 1 reading the reply, 1 prepare) | 3.469 → 3.111 | 3.525 → 3.296 | 45.4k / 355.8k | $1.47 | best from iteration 7; prepare 331 + 3.8 per iteration; 58 of 144 test problems not converged |
| channels64-solver-score_only-r2 | 7 | Alaina | 20 | 10 (6 cost check, 4 prepare) | 3.466 → 3.314 | 3.528 → 3.544 | 65.1k / 295.0k | $1.24 | best from iteration 7; prepare 327 + 16.1 per iteration; 39 of 144 test problems not converged |
| channels64-solver-score_only-r3 | 7 | Alaina | 20 | 7 (5 cost check, 2 prepare) | 3.471 → 3.015 | 3.526 → 3.221 | 56.1k / 201.0k | $0.86 | best from iteration 18; prepare 107 + 6.1 per iteration; 40 of 144 test problems not converged |
| work-score-no-prepare/channels64-precond-llm_only-r1 | 5 (round 2, work score) | Alaina | 20 | 8 (6 cost check, 2 prepare) | 3.479 → 2.636 | 3.541 → 2.663 | 61.9k / 146.1k | $0.64 | best from iteration 9, 5.2 matvecs per iteration; wall-clock 0.16× the seed's |
| work-score-no-prepare/channels64-precond-llm_only-r2 | 5 (round 2, work score) | Alaina | 20 | 11 (8 prepare, 3 cost check) | 3.452 → 2.431 | 3.608 → 2.461 | 55.1k / 117.0k | $0.52 | best from iteration 19, 10.0 matvecs per iteration; wall-clock 0.19× the seed's |
| work-score-no-prepare/channels64-precond-llm_only-r3 | 5 (round 2, work score) | Alaina | 20 | 5 (3 cost check, 1 prepare, 1 loading the code) | 3.454 → 2.518 | 3.540 → 2.549 | 85.3k / 118.5k | $0.55 | best from iteration 14, 4.9 matvecs per iteration; wall-clock 0.11× the seed's |
| work-score-no-prepare/channels64-precond-ours-r1 | 5 (round 2, work score) | Alaina | 20 | 3 (3 cost check) | 3.124 → 2.311 | 3.307 → 2.347 | 79.8k / 161.9k | $0.72 | best from iteration 3, 8.0 matvecs per iteration; wall-clock 0.86× the seed's |
| work-score-no-prepare/channels64-precond-ours-r2 | 5 (round 2, work score) | Alaina | 20 | 6 (3 prepare, 2 cost check, 1 tuning) | 3.134 → 2.375 | 3.296 → 2.472 | 52.0k / 178.6k | $0.76 | best from iteration 12, 6.0 matvecs per iteration; wall-clock 0.20× the seed's |
| work-score-no-prepare/channels64-precond-ours-r3 | 5 (round 2, work score) | Alaina | 11 | 15 (3 prepare, 3 cost check, 9 asking the model) | 3.130 → 2.352 | 3.301 → 2.398 | 31.9k / 96.4k | $0.42 | best from iteration 4, 8.6 matvecs per iteration; wall-clock 0.33× the seed's |
| work-score-no-prepare/channels64-precond-score_only-r1 | 5 (round 2, work score) | Alaina | 20 | 6 (1 running, 3 cost check, 1 loading the code, 1 tuning) | 3.150 → 2.425 | 3.296 → 2.408 | 75.3k / 147.7k | $0.66 | best from iteration 17, 33.6 matvecs per iteration; wall-clock 2.04× the seed's |
| work-score-no-prepare/channels64-precond-score_only-r2 | 5 (round 2, work score) | Alaina | 20 | 6 (4 cost check, 1 loading the code, 1 running) | 3.113 → 2.527 | 3.291 → 2.594 | 54.1k / 149.4k | $0.65 | best from iteration 8, 9.4 matvecs per iteration; wall-clock 0.26× the seed's |
| work-score-no-prepare/channels64-precond-score_only-r3 | 5 (round 2, work score) | Alaina | 16 | 9 (2 cost check, 1 prepare, 2 tuning, 4 asking the model) | 3.127 → 2.524 | 3.344 → 2.575 | 52.3k / 80.9k | $0.37 | best from iteration 13, 14.7 matvecs per iteration; wall-clock 0.39× the seed's |
| iteration-score/channels64-precond-llm_only-r1 | 5 (round 1) | Alaina | 20 | 3 (0 timeouts > 900 s) | 2.883 → 1.385 | 2.962 → 1.467 | 67.6k / 111.3k | $0.51 | best from iteration 5; one iteration costs 54× the seed's |
| iteration-score/channels64-precond-llm_only-r2 | 5 (round 1) | Alaina | 20 | 4 (3 timeouts > 900 s) | 2.883 → 0.857 | 2.962 → 0.868 | 98.0k / 118.9k | $0.57 | best from iteration 18; one iteration costs 23806× the seed's |
| iteration-score/channels64-precond-llm_only-r3 | 5 (round 1) | Alaina | 20 | 2 (0 timeouts > 900 s) | 2.883 → 0.974 | 2.962 → 0.990 | 99.4k / 135.8k | $0.64 | best from iteration 15; one iteration costs 796× the seed's |
| iteration-score/channels64-precond-ours-r1 | 5 (round 1) | Alaina | 20 | 9 (7 timeouts > 900 s) | 2.559 → 0.854 | 2.714 → 0.871 | 68.6k / 43.3k | $0.24 | best from iteration 11; one iteration costs 772× the seed's |
| iteration-score/channels64-precond-ours-r2 | 5 (round 1) | Alaina | 20 | 5 (5 timeouts > 900 s) | 2.559 → 1.448 | 2.714 → 1.554 | 107.3k / 59.3k | $0.34 | best from iteration 15; one iteration costs 28× the seed's |
| iteration-score/channels64-precond-ours-r3 | 5 (round 1) | Alaina | 20 | 15 (12 timeouts > 900 s) | 2.559 → 1.906 | 2.714 → 1.958 | 57.5k / 73.5k | $0.35 | best from iteration 3; one iteration costs 14× the seed's |
| iteration-score/channels64-precond-score_only-r1 | 5 (round 1) | Alaina | 20 | 6 (4 timeouts > 900 s) | 2.559 → 1.601 | 2.714 → 1.605 | 103.1k / 101.3k | $0.50 | best from iteration 17; one iteration costs 26× the seed's |
| iteration-score/channels64-precond-score_only-r2 | 5 (round 1) | Alaina | 20 | 7 (2 timeouts > 900 s) | 2.559 → 0.790 | 2.714 → 0.794 | 103.9k / 82.0k | $0.43 | best from iteration 14; one iteration costs 3045× the seed's |
| iteration-score/channels64-precond-score_only-r3 | 5 (round 1) | Alaina | 20 | 6 (4 timeouts > 900 s) | 2.559 → 0.726 | 2.714 → 0.731 | 81.5k / 138.3k | $0.63 | best from iteration 20; one iteration costs 228× the seed's |
| pilot-helmholtz-inclusions-ours-sonnet | 18 (pilot) | Alaina | 5 | 1 (running: > 900 s) | 3.234 → 3.104 | 3.399 → 3.319 | 50.4k / 29.0k | $0.39 | Helmholtz; mean log10 work; best from call 5 (one line sweep per side: cost 27.9 → 16.8, more iterations) |
| helmholtz-inclusions-ours-sonnet-r1 | 18 (round 1) | Alaina | 15 | 0 | 3.210 → 3.100 | 3.399 → 3.359 (rescored alone: 3.287) | 138.5k / 87.6k | $1.15 | Helmholtz; best from call 14; two V-cycles per call, complex coarse correction, coarse shift scales; cost 32 per iteration, iterations 12 / 19 / 35 / 92 / 294 |
| helmholtz-inclusions-score_only-sonnet-r1 | 18 (round 1) | Alaina | 15 | 0 | 3.210 → 3.122 | 3.398 → 3.337 (rescored: 3.352) | 127.3k / 88.8k | $1.14 | Helmholtz; best from call 9; cheaper smoothing (one line sweep per side), cost 16 |
| helmholtz-inclusions-llm_only-sonnet-r1 | 18 (round 1) | Alaina | 15 | 0 | 3.502 → 3.177 | 3.663 → 3.366 (rescored: 3.380) | 124.3k / 90.0k | $1.15 | Helmholtz; no tuning, starts from the textbook θ; best from call 11; cheaper smoothing, cost 16 |
| helmholtz-inclusions-ours-sonnet-r2 | 18 (round 2) | Alaina | 15 | 0 | 3.217 → 3.006 | 3.398 → 3.240 (rescored: 3.235) | 132.1k / 87.2k | $1.14 | Helmholtz; best from call 13; W-cycle on the upper levels, extra coarse shift, complex coarse-correction phase, deep correction weight; cost 21 |
| helmholtz-inclusions-score_only-sonnet-r2 | 18 (round 2) | Alaina | 15 | 0 | 3.210 → 3.115 | 3.399 → 3.307 (rescored: 3.332) | 126.7k / 87.4k | $1.13 | Helmholtz; best from call 5; cheaper smoothing plus an extra coarse shift; cost 16 |
| helmholtz-inclusions-llm_only-sonnet-r2 | 18 (round 2) | Alaina | 15 | 0 | 3.478 → 3.253 | 3.658 → 3.448 (rescored: 3.464) | 124.2k / 88.2k | $1.13 | Helmholtz; no tuning; best from call 3 (shift and cheaper smoothing); cost 16 |
| helmholtz-inclusions-ours-sonnet-r3 | 18 (round 3) | Alaina | 15 | 0 | 3.212 → 3.120 | 3.455 → 3.302 (rescored: 3.303) | 133.7k / 89.7k | $1.16 | Helmholtz; best from call 15; second coarse visit, separate fine/coarse correction weights, wider α range (report); cost 23 |
| helmholtz-inclusions-score_only-sonnet-r3 | 18 (round 3) | Alaina | 15 | 0 | 3.205 → 3.082 | 3.377 → 3.265 (rescored: 3.288) | 129.6k / 89.2k | $1.15 | Helmholtz; best from call 15; separate pre/post line weights, coarse shift, W-cycle second visit; cost 20 |
| helmholtz-inclusions-llm_only-sonnet-r3 | 18 (round 3) | Alaina | 15 | 0 | 3.486 → 3.181 | 3.658 → 3.363 (rescored: 3.368) | 120.4k / 88.9k | $1.13 | Helmholtz; no tuning; best from call 6 (complex smoother weights); cost 16 |
| helmholtz-inclusions-ours-sonnet-fromr2-r1 | 18b | Alaina | 15 | 0 | 3.040 → 2.947 | 3.203 → 3.181 (rescored: start 3.249 → 3.216) | 134.7k / 85.8k | $1.13 | Helmholtz from `ours` r2's best program; best from call 9: level-dependent shift (β grows with depth), post-smoother scale, second-visit weight |
| helmholtz-inclusions-score_only-sonnet-fromr2-r1 | 18b | Alaina | 15 | 0 | 3.022 → 2.942 | 3.242 → 3.227 (rescored: 3.220) | 124.3k / 83.3k | $1.08 | Helmholtz from `ours` r2's best; best from call 10: coarse shift growing with depth (one new θ) |
| helmholtz-inclusions-llm_only-sonnet-fromr2-r1 | 18b | Alaina | 15 | 0 | 3.031 → 3.026 | 3.232 → 3.242 (rescored: 3.246) | 118.4k / 86.1k | $1.10 | Helmholtz from `ours` r2's best; no improvement (new numbers it added stay untuned) |

## Results log

One entry per finished step: date, who, and the headline result in a sentence or two, with
the folder it came from.

| Step | Date | Who | Result | Folder |
|---|---|---|---|---|
| 0 | | Artemis | Enzyme's gradients through all solver iterations match finite differences | `julia/idea2/check_harness.jl` |
| 18b | 2026-12-05 | Alaina | **Helmholtz from the best program** (one round, same settings as step 18; seed `seeds/precond_helmholtz_best_ours_r2.jl` = `ours` r2's best program with its tuned θ as THETA0, so `llm_only` starts as strong as the others). Rescored together: start (`ours` r2) 3.249, `ours` 3.216, `score_only` 3.220, `llm_only` 3.246. At most ≈ 1.07× less work, close to the noise: the same start program scored 3.235 and 3.249 in two rescorings and 3.203 vs 3.242 as the start of two searches. Validation improved more (≈ 3.03 → 2.94–2.95) than test: the gains are at the trained frequencies (iterations at 16 wavelengths 112 → 92 / 106) while 32 wavelengths, never trained on, got worse (405 → 488 / 466), a sign of fitting the training range. `ours` and `score_only` both added a coarse shift that grows with level depth; `llm_only` made no improvement (its new parameters stayed at their starting values). The report was used (67% of `ours` replies vs 0%) with no gain. Conclusion: from a strong start the search plateaus, as with the AMG seed for diffusion. Cost $3.31. | `results/idea2/helmholtz-inclusions-*-sonnet-fromr2-r1`, `results/idea2/baselines-work/helmholtz_inclusions-runs-fromr2.md`, `results/idea2/summary-helmholtz-inclusions-sonnet-fromr2/` |
| 18 | 2026-12-04 | Alaina | **Helmholtz, 3 modes × 3 repeats** (`inclusions`, Sonnet 5.5, `--explore`, 15 calls; trained on 2–16 wavelengths, tested on 2–32; every program rescored alone, mean log10 work). Baselines: no preconditioner 4.903 (none converge), textbook shifted-Laplacian multigrid (seed at THETA0: α = 1, β = 1, line Gauss–Seidel) 3.661, seed after Enzyme tuning only 3.393, exact shifted Laplacian by sparse LU 3.179, direct solve of A by sparse LU 2.536 (sparse factorisations are not allowed in LLM programs). Mean best test score: `ours` 3.283 (SD 0.04; runs 3.312 / 3.235 / 3.303), `score_only` 3.335 (0.05; 3.386 / 3.332 / 3.288), `llm_only` 3.401 (0.05; 3.372 / 3.464 / 3.368). Exact permutation tests: `ours` vs `llm_only` p = 0.10 (every `ours` run better: the smallest p possible with 3 vs 3), `ours` vs `score_only` p = 0.30, `score_only` vs `llm_only` p = 0.30 (with search-time scores: 0.90, 0.10, 0.10). So tuning helps and the report does not measurably, as for diffusion; the LLM does use the report (58% of `ours` replies use its terms vs 2%; bounds of unflagged parameters widened 18% vs 5%). Enzyme tuning of the seed alone gives the largest single step (3.661 → 3.393, ≈ 1.85× less work, β tuned to 0.34 with a damped coarse smoother, a regime the textbook β ≥ 0.5 rule excludes); `llm_only`'s 15 calls end where one tuning pass starts (3.401 vs 3.393). LLM edits found two routes: cheaper smoothing (one line sweep per side, cost 27 → 16) and stronger cycles (W-cycle or second coarse visit, separate coarse shifts, complex correction weights; cost 20–34, fewer iterations). Best program `ours` r2 3.235: 1.29× less work than the tuned seed, 2.7× less than the textbook settings, 1.14× more than the exact shifted Laplacian; `ours` r1 and r3 need fewer iterations at 32 wavelengths (never trained on) than the exact shifted Laplacian (294 / 340 vs 376). In 2D the sparse direct solve wins by far (601 vs ≥ 10 445 matvecs at 32 wavelengths). Cost $10.28 for 9 runs (+ $0.39 pilot). | `results/idea2/helmholtz-inclusions-*-sonnet-r*`, `results/idea2/baselines-work/helmholtz_inclusions-runs.md`, `results/idea2/summary-helmholtz-inclusions-sonnet/` |
| 0 | | Artemis | Tuning the Jacobi-polynomial seed alone lowers its median iterations at contrast 10⁴ from 480 to 371 | |
| 15 | 2026-11-30 | Artemis | Strong seed `julia/idea2/seeds/precond_sa_amg.jl`: multilevel smoothed-aggregation AMG in plain Julia within the rules (hierarchy in `prepare`, prolongations as row vectors, dense Cholesky on the coarsest ≤ 100 unknowns; θ = fine SOR weight, coarser-level SOR weight, coarse-correction weight; THETA0 = standard V-cycle with symmetric Gauss–Seidel). Test score (`channels`, untuned): 2.620 at N = 64, 2.690 at N = 128, vs AlgebraicMultigrid.jl 2.598 / 2.679; through `search.py --seed-only` after tuning, 2.560 at N = 64. Use **`--m 10`**: with the default m = 30, AMG reaches round-off within the training iterations (loss ≈ −15), the gradient is noise and the report's check fails (Enzyme −1.8 vs finite differences −126); with m = 10 they agree to 2e-4 and an evaluation takes ~53 s at N = 64. Two bugs found on the way, for anyone writing V-cycles: post-smoothing must repeat the pre-smoothing order (forward, then backward) to keep the preconditioner symmetric, and a 20-step power iteration underestimates ρ(D⁻¹A) at high contrast (Gershgorin bound used instead). `search.py` starts whatever `julia` is first on the PATH; it must be the 1.11 of the Manifest (e.g. `PATH=~/.juliaup/bin:$PATH`). | `julia/idea2/seeds/precond_sa_amg.jl` |
| 17 (early) | 2026-11-30 | Artemis | The same comparison at N = 128 (programs found at N = 64, unchanged). AMG-PCG Ruge–Stüben 2.623 (14 iterations at 10⁸), smoothed aggregation 2.679; only `score_only`-r1 still beats them (2.527, 1.25× less work than Ruge–Stüben), but its iterations double with the grid (43 → 99 at 10⁸) while AMG's stay flat (12 → 14), so it would lose at N = 256. The other two N = 64 winners fall behind AMG (`ours`-r2 2.737, `ours`-r3 2.780): their dense coarse solves and prepare grow from 24–30 to 175–195 matvecs. With AMG's V-cycle at its operation count, AMG scores ≈ 2.43–2.46, ahead of every program. So the found programs do not beat AMG once the grid grows. | `results/idea2/baselines-work/channels128.*` |
| 16 (pilot), 17 | 2026-11-30 | Artemis | `channels128` rescored with all 30 Phase 1 best programs (Kimi round 3 + Sonnet step 13) and the Sonnet AMG-seed pilot. **Pilot 2.429: beats AMG-PCG Ruge–Stüben 2.623 and smoothed aggregation 2.677 (≈ 1.55× less work), at every contrast** (iterations 10 / 20 / 27 at 10⁰ / 10⁴ / 10⁸, 11.1 matvecs per iteration, prepare+setup 46; Ruge–Stüben 6 / 13 / 14, 24.9, 108). Sonnet step-13 programs: 3 of 15 below AMG (best `llm_only`-sonnet-r3 2.561), the rest 2.70–3.08 (exact coarse solves, 160–950 matvecs of setup). Kimi's best is still `score_only`-r1 (2.526). Timed costs vary between runs (some Kimi programs moved by up to ~0.1 from the earlier N = 128 table), so differences under ~0.1 are within noise; the pilot's 0.19 margin is not. Caveat: AMG at its operation count ≈ 2.43–2.46, level with the pilot. | `results/idea2/baselines-work/channels128.*`, `results/idea2/pilot-amg-channels128-precond-ours-sonnet` |
| 16, 17 | 2026-12-01 | Artemis | **Superseded by a fairer comparison.** With counted costs and a sweep of library AMG settings, the best AMG (SA, ε = 0.08, fwd/bwd GS) scores counted 2.317 / 2.297 / 2.299 at N = 64 / 128 / 256 (timed ≈ 2.42); the old pilot ties it at N = 128 and loses at 256. Corrected AMG seed `precond_sa_amg_v2.jl`, tuned only: 2.280 / 2.279 / 2.290. Phase 2 runs (6 × 30 calls, N = 256): best `amgv2`-struct-r2 2.259 / 2.224 / 2.262 and r3 2.244 / 2.237 / 2.262 counted (timed 2.38–2.41), iterations 11 / 14 / 15–16 vs AMG 12 / 16 / 18 at N = 256, setup 93 vs 99: **1.1–1.17× less work than the best library AMG at every grid size**. On `inclusions` N = 128 (not searched on): r2 2.184, r3 2.192, tuned seed 2.198 vs best AMG 2.277 (≈ 1.2×). Not claimed: programs from the pilot seed (2.155–2.18 at N = 256) rely on a 700-unknown dense coarse factorisation whose timed setup hides ~350 matvecs of work, and tie AMG at N = 128; r1's Jacobi variant wins only at N = 256. | `results/idea2/baselines-work/*-final.*`, `results/idea2/channels256-*struct-r*` |
| A1 | 2026-11-30 | Alaina | Step-length corrections for TextGrad (Part A). Offline, on 7,606 saved proposals: learned corrections (fitted on other families) transfer but help little (mean one-step gain 0.23 → 0.24–0.29); checking the step with loss values helps a lot (accept/reject 0.41 at no extra cost, 3-point line search 0.56, 5-point 0.66; best possible 0.74). In 20-step runs on the 20-problem subset: per LLM call, all three rules beat uncorrected TextGrad on 12–13 of 20 problems (search3: median log10 gap −0.45 vs −0.25, p = 0.10); per loss evaluation the gains vanish except for accept, and (1+1)-ES stays ahead (−0.83 at 60 evaluations). | `results/idea1/stepsize/`, `results/idea1/steprule-*` |
| 13b | 2026-11-30 | Alaina | Sonnet 5.5 with `--explore` (explore and blend rules for every mode, converged-tuning note for `ours`), same setup as step 13. Mean best test score: `llm_only` 2.41 (SD 0.03), `ours` 2.43 (0.03), `score_only` 2.45 (0.09); permutation p = 0.32–0.76, so still no mode difference, and the same level as step 13 (2.42–2.44). The prompt did change behaviour: 81 of 300 programs used blend weights (1 of 300 in step 13), smoothed prolongations appeared in 154 vs 91, and `ours` saw the converged note in 38 of 100 prompts. The report flagged more parameters as having no effect (24, vs 1 in step 13) and Sonnet removed 62% of them (unflagged: 9%); 12% of `ours` replies cite the report vs 3%. `ours` led on validation after every 5 calls (2.34 vs 2.36 and 2.38 after 20) but not on test. Conclusion: on `channels` at N = 64 all modes reach the same level (≈ 2.35–2.45) whatever the feedback; the report changes what the LLM does but not what it finds. Cost $7.92 for 15 runs. | `results/idea2/channels64-precond-*-sonnet-explore-r*`, `results/idea2/summary-precond-sonnet-explore/` |
| 13 | 2026-11-30 | Alaina | Sonnet 5.5, `channels` + `precond`, full score, 5 repeats (same setup as Kimi's round 3; tuned seed ≈ 3.29 on test). Mean best test score: `llm_only` 2.42 (SD 0.07), `ours` 2.44 (0.09), `score_only` 2.44 (0.06); permutation p = 0.63–0.90, so no mode difference. Against Kimi's round 3 (2.70 / 2.80 / 2.78) every mode does about 1.9× less work, all 15 runs beat the tuned seed by 5–16× in work, and real time agrees with the work score (0.07–0.18× the seed's time). Every mode reaches ≈ 2.38 on validation within 5 calls and then barely moves: almost every best program is the same design (two-level, 4 × 4 aggregation, exact coarse solve). The report: a parameter stuck at a bound gets its bound widened 15/15 times (control: 30% / 18% of unflagged parameters get a bound widened in `ours` / `score_only`); 18% of `ours` replies cite it vs 1%; tuning had converged in about half the `ours` reports. Against Artemis's baselines at N = 64 (her machine): 14 of 15 best programs score below AMG-PCG Ruge–Stüben (2.565). Cost $7.34 for 15 runs. | `results/idea2/channels64-precond-*-sonnet-r*`, `results/idea2/summary-precond-sonnet/` |
| 4, 14 | 2026-11-30 | Artemis | Baselines in work units, through the harness's own `evaluate_iterations` (AMG from AlgebraicMultigrid.jl, V-cycle with symmetric Gauss–Seidel, hierarchy built in `prepare` so its setup counts), with all 15 round-3 best programs and the tuned seed rescored on the same machine. Test score: AMG-PCG Ruge–Stüben 2.565 (12 iterations at 10⁸, 23.0 matvecs per V-cycle, setup 113), smoothed aggregation 2.598 (36 iterations at 10⁸, 15.9, setup 80), SGS-PCG 2.944, Jacobi-PCG 2.978, tuned seed 3.255. 3 of 15 best programs beat both AMGs: `score_only`-r1 2.389 (1.5× less work than Ruge–Stüben), `ours`-r2 2.506, `ours`-r3 2.554 (4 unconverged); `llm_only`-r5 2.584 is between them. The best programs win by cheap iterations (4.6–8.6 matvecs) and small setup (24–31), not by fewer iterations. Caveat: timed, AMG's V-cycle costs about 2× its operation count (7.9 and 12.4 matvecs counted; the hand-written SGS shows the same 2×). Counting AMG's operations instead puts it at ≈ 2.40, level with the best program. So at N = 64: on par with AMG, ahead under the harness's own rule. | `results/idea2/baselines-work/channels64.*` |
| 5 (round 3) | 2026-11-27 | Alaina | Precond, full score, 5 repeats (tuned seed ≈ 3.28 on test; untuned 3.53). Mean best test score: `ours` 2.70 (SD 0.15), `llm_only` 2.78 (0.22), `score_only` 2.80 (0.25); ranks `ours` 2, 4, 6, 8, 10, `score_only` 1, 9, 11, 12, 14, `llm_only` 3, 5, 7, 13, 15. `ours` is ahead by about 0.08–0.10 (≈1.2× less work) and leads on validation after every 5 calls, but permutation tests give p = 0.44 (vs `score_only`) and 0.49 (vs `llm_only`); at this spread a 0.1 difference needs roughly 60 runs per mode to confirm. Use of the report is now clear: a parameter stuck at a bound gets its bound widened in 62% of cases (8/13) vs 3% (1/31) in `score_only`; a no-effect parameter is dropped 92% (11/12) vs 50% (8/16); 28% of replies cite the report vs 4%. Every best program does less work than the tuned seed (1.7–8×). $12.91 for 15 runs. | `results/idea2/channels64-precond-*`, `results/idea2/summary-precond-round3/` |
| 6 | 2026-11-22 | Alaina | Use of the gradient report, pooled over all 27 `channels` runs of Phase 1a–b (`summarize.py`): a parameter the report flags as having no effect is gone from the next program 78% of the time in `ours` (78/100) vs 40% in `score_only` (68/172), which computes the same report but does not show it; unflagged parameters disappear 33% / 38% of the time. A parameter flagged as stuck at a bound gets that bound widened 18% (6/34) vs 13% (7/52), the same as the control rate for unflagged parameters (13% / 12%). 22% of `ours` replies cite the report's terms (37/171) vs 1% (2/176). So Kimi reads the report and prunes parameters it calls useless, but does not widen stuck bounds, and the pruning has not shown up as better programs. Most no-effect cases come from round 1 (70 of 100). | `results/idea2/summary-*/summary.md` |
| 7 | 2026-11-22 | Alaina | Solver frame, full work score (seed ≈ 3.53 on test). Best test scores: `score_only` 3.30 / 3.54 / 3.22 (mean 3.35), `ours` 3.44 / 3.65 / 3.11 (3.40), `llm_only` 3.63 / 3.22 / 3.57 (3.47). Gains are small (best run `ours`-r3, 2.6× less work than the seed), 4 of 9 best programs do worse than the seed on test despite better validation scores, and every best program stalls at the highest contrast (median ≈ 540 iterations, extrapolated past the 500 cap). No mode difference: ranks `ours` 1, 5, 9; `score_only` 3, 4, 6; `llm_only` 2, 7, 8. Output tokens were high (200–316k per run). | `results/idea2/channels64-solver-*` |
| 5 (rescored) | 2026-11-21 | Alaina | All 18 Phase 1a runs rescored on the test split with prepare + setup counted as work (`rescore.py`, `test_rescored.json`; seed ≈ 3.28, untuned 3.53). Round 1 (iteration score): every best program is now worse than the seed (3.58–5.98; prepare up to 944,000 matvecs). Round 2 (work score without prepare): `llm_only` 2.70 / 2.84 / 2.56 (mean 2.70), `ours` 3.30 / 2.54 / 2.90 (2.91), `score_only` 3.61 / 2.68 / 2.92 (3.07); `ours`-r1 and `score_only`-r1 are worse than the seed because their gains came from heavy prepare. The round-2 lead of `ours` does not survive full cost accounting, and no mode difference is clear; Phase 1a has no clean comparison until it runs under the full score. | `test_rescored.json` in `results/idea2/work-score-no-prepare/` and `iteration-score/` |
| 5 (round 2) | 2026-11-19 | Alaina | Work score (mean log10 matvecs, test): `ours` 2.35 / 2.47 / 2.40 (mean 2.41), `score_only` 2.41 / 2.59 / 2.58 (2.53), `llm_only` 2.66 / 2.46 / 2.55 (2.56); tuned seed 3.30. Every run cuts work 5–15×; `ours` takes ranks 1, 2 and 5 of 9. Only 2 timeouts (36 in round 1). Caveats: n = 3; `ours`-r3 and `score_only`-r3 lost 9 and 4 calls to connection errors; work excludes `prepare` (and `setup`), and in wall-clock time on the test problems (which includes `prepare`, since it runs inside the timed loop for new problems) the ranking differs (`llm_only` 0.11–0.19× the seed's time, `ours` 0.20–0.86×, `score_only` 0.26–2.04×). | `results/idea2/work-score-no-prepare/` |
| 5 | 2026-11-18 | Alaina | All 9 runs cut mean log10 test iterations from 2.71 (2.96 untuned for `llm_only`) to 0.73–1.96; mode means: `score_only` 1.04, `llm_only` 1.11, `ours` 1.46, with a spread within each mode larger than the gaps between modes. But the best programs use dense n × n_c coarse operators, so one iteration costs 15–24,000× the seed's, and every best program is slower than the tuned seed in wall-clock time (1.7–190×). Iteration count alone rewards this; cost has to enter the score before steps 7 and 9. | `results/idea2/iteration-score/` |
| 2–3 | 2026-11-17 | Alaina | With `prepare(P)` both frames work without Enzyme failures. precond: test 2.714 → 2.031, median iterations at contrast 10⁸ 9623 → 100 (pilot2 on the old harness reached 1.743); solver: test 3.452 → 2.562, contrast 10⁸ 3260 → 617 | `results/idea2/pilot4-channels64-*-ours` |
| 4 (pilot) | 2026-10-17 | Alaina | Inclusions, N = 128: AMG-PCG 8 → 251 iterations from contrast 10⁰ to 10⁸; Helmholtz inclusions with exact shifted Laplacian 15 → 260 (2 → 32 wavelengths) | `results/baselines_*.csv` |

## What gets recorded

Each run writes `results/idea2/<name>/`: `config.json` (settings and git commit),
`candidates.jsonl` (one row per program: the LLM's reply, the code, its evaluation, score,
whether it improved, and running call and token counts), and `test.json` (best and starting
program on the test split: score, median iterations per contrast level, converged counts,
θ).

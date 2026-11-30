# Idea 2, Phase 2: comparing with AMG, the AMG seed, and the Prime Intellect engine

Notes for Alaina (and her Claude) on what Artemis did on 2026-11-30, after pulling round 3.
Same format as [idea2_changes.md](idea2_changes.md). Nothing here changes how Phase 1 runs
were scored; the Phase 1 code paths are unchanged except that `llm.py` gained an engine.
The status table and results log in [idea2_runs.md](idea2_runs.md) are updated to match.

In short:
1. **Baselines in work units (steps 4, 14).** AMG-PCG and the other baselines scored by the
   harness's own `evaluate_iterations`, next to the 15 round-3 best programs, on one machine.
2. **At N = 64 the best Phase 1 programs are level with AMG; at N = 128 they fall behind.**
3. **AMG seed (step 15):** `julia/idea2/seeds/precond_sa_amg.jl`, multilevel smoothed
   aggregation in plain Julia within the rules; scores the same as AlgebraicMultigrid.jl.
4. **Prime Intellect engine (step 11, done here so it is not written twice):**
   `--model prime:<model id>@<effort>` in `python/idea1/llm.py`.
5. **Kimi pilot from the AMG seed:** works, no improvement in 5 calls.
6. **Next:** a 5-call pilot with Claude Sonnet 5.5 (medium effort) from the AMG seed, then
   Phase 2 runs.

## 1. Baselines in the same work units

New `julia/idea2/score_baselines.jl`. It includes `harness.jl` and scores every method
with `evaluate_iterations` on the test split (16 instances × 9 contrasts, flexible CG,
1e-8, cap 500, work = prepare + setup + iterations × (1 + cost), cost timed against
`matvec!`), so baselines and LLM programs are measured identically:

- Jacobi-PCG and symmetric Gauss–Seidel-PCG, written as fixed `Candidate`s;
- AMG-PCG from **AlgebraicMultigrid.jl** (smoothed aggregation and Ruge–Stüben, one V-cycle,
  symmetric Gauss–Seidel smoothing: the same defaults as pyamg). The hierarchy is built in
  `prepare`, so AMG's setup counts as fixed work, like any program's;
- the best program of each run folder given on the command line (code from
  `candidates.jsonl`, tuned θ from `test.json`), and the tuned seed once, **rescored on the
  same machine** (cost is a timing ratio, so mixing machines is avoided).

AlgebraicMultigrid lives in its own small environment, `julia/idea2/baselines/`, stacked on
the load path, so the main `julia/Manifest.toml` is untouched:

```
julia --project=julia/idea2/baselines -e 'using Pkg; Pkg.instantiate()'   # once
JULIA_LOAD_PATH="@:$PWD/julia/idea2/baselines:@stdlib" julia --project=julia \
    julia/idea2/score_baselines.jl channels 64 results/idea2/channels64-precond-*-r*
```

Outputs: `results/idea2/baselines-work/<family><N>.{json,md}`. About 2 min at N = 64,
5 min at N = 128.

## 2. Results: Phase 1 programs vs AMG

Test score (mean log10 work, lower is better), `channels`, programs found at N = 64 and run
unchanged at N = 128:

| Method | N = 64 | N = 128 | Iterations at 10⁸ (64 / 128) | Cost per iteration (64) |
|---|---|---|---|---|
| `score_only`-r1 (best program) | **2.389** | **2.527** | 43 / 99 | 4.6 |
| `ours`-r2 | 2.506 | 2.737 | 36 / 32 | 8.6 |
| `ours`-r3 | 2.554 | 2.780 | 48 / 40 | 5.6 |
| AMG-PCG, Ruge–Stüben | 2.565 | 2.623 | 12 / 14 | 23.0 |
| AMG-PCG, smoothed aggregation | 2.598 | 2.679 | 36 / 40 | 15.9 |
| SGS-PCG | 2.944 | 3.382 | 310 / 1760 | 4.0 |
| Jacobi-PCG | 2.978 | 3.620 | 2636 / 50000 | 0.0 |
| tuned seed (Jacobi polynomial) | 3.255 | 3.847 | 9623 / 35354 | 2.5 |

- At N = 64, 3 of 15 programs beat both AMGs under the harness's rule (best: 1.5× less
  work), by cheap iterations and small setup, not by fewer iterations.
- **Caveat on timing.** Timed, AMG's V-cycle costs about 2× its operation count (counted:
  7.9 matvecs for smoothed aggregation, 12.4 for Ruge–Stüben; the hand-written SGS shows the
  same 2×, so the rule is even-handed). Counting AMG's operations instead puts it at ≈ 2.40
  (N = 64) and ≈ 2.43–2.46 (N = 128), level with or ahead of every program.
- **At N = 128 the programs do not scale.** `score_only`-r1's iterations double with the grid
  (fixed 8 × 8 coarse grid) while AMG's stay flat; `ours`-r2/r3 use dense coarse solves whose
  setup grows from ~25 to ~175–195 matvecs. Timing also favours dense BLAS work per flop, so
  dense coarse solves look cheaper than they are at small N.
- Conclusion for the paper: from the Jacobi seed, Kimi + Enzyme finds solvers that match
  AMG on small grids but not as the grid grows. Hence the AMG seed and N = 128 for Phase 2.

## 3. AMG seed: `julia/idea2/seeds/precond_sa_amg.jl`

Multilevel smoothed-aggregation AMG as a `precond` program, ~260 lines, Base + LinearAlgebra
only, so the LLM can read and change every part (aggregation, smoothing, cycle, coarse solve):

- `prepare(P)` (not differentiated): strength graph (ε = 0, every connection), greedy
  three-pass aggregation, normalised constant tentative prolongation, one damped-Jacobi
  smoothing step (ω = 4/3 / ρ, ρ the Gershgorin bound on ρ(D⁻¹A)), Galerkin coarse matrix
  Pᵀ A P (sparse products with dense markers), until ≤ 100 unknowns (`MAX_COARSE`); dense
  Cholesky on the coarsest level. Matrices are plain row-pointer/column/value vectors;
  prolongations one row per fine unknown (restriction applied by scattering).
- `precond!`: one V-cycle from x = 0, symmetric SOR (forward then backward) before and after
  the coarse correction.
- θ = `fine_sor_weight`, `coarse_sor_weight`, `coarse_correction_weight`; THETA0 = [1, 1, 1]
  is the standard V-cycle with symmetric Gauss–Seidel.

Checks (`channels` test split, untuned):

| | Iterations 10⁰ / 10⁴ / 10⁸ | Score N = 64 | Score N = 128 |
|---|---|---|---|
| this seed | 9 / 21 / 41 (64), 10 / 28 / 49 (128) | 2.620 | 2.690 |
| AlgebraicMultigrid.jl, smoothed aggregation | 8 / 20 / 36 (64), 9 / 26 / 40 (128) | 2.598 | 2.679 |

Through `search.py --seed-only` (mock model): cost check 17–18 matvecs, prepare < 1 s,
tuned test score 2.560 at N = 64, evaluation ~53 s at N = 64 and ~170 s at N = 128.

**Use `--m 10` with this seed.** With the default m = 30, AMG reaches round-off within the
training iterations (training loss ≈ −15), the gradient is noise, and the report's
gradient check fails (Enzyme −1.8 vs finite differences −126). With m = 10 they agree to
2e-4, and the report's loss by contrast shows the high contrasts as the weak spot.

Two bugs found while writing it, worth knowing for any V-cycle the LLM writes: the
post-smoothing must repeat the pre-smoothing order (forward, then backward), or the
preconditioner is not symmetric and CG fails on some problems; and a 20-step power iteration
underestimated ρ(D⁻¹A) at high contrast, making the prolongation smoothing too strong.

`search.py` has a new option **`--seed <file in julia/idea2/seeds/>`** (default: the
frame's simple seed, as before).

## 4. Prime Intellect engine (step 11)

`python/idea1/llm.py`:
- `env_value(var)` reads a setting from the environment or `.env` (`kimi_api_key()` uses it).
- `KimiEngine` has `self.api_base` instead of the hard-coded URL (behaviour unchanged).
- New `PrimeEngine(KimiEngine)`: model `prime:<model id>@<effort>`, e.g.
  `prime:anthropic/claude-sonnet-5.5@medium`. Base URL `https://api.pinference.ai/api/v1`,
  key `PRIME_API_KEY` in `.env`, optional `PRIME_TEAM_ID` (sent as `X-Prime-Team-ID`),
  `reasoning_effort` from the `@` part, `max_tokens` 64000. Same streaming, retries and
  token counting as Kimi. `get_engine` picks it for `prime:` names.
- Model ids are as listed by `GET /models`. Relevant ones (price per million tokens in /
  out): `anthropic/claude-sonnet-5.5` $2 / $10 (efforts low–max, default high, so pass
  `@medium` explicitly), `anthropic/claude-opus-5.5` $4 / $20, `openai/gpt-6.2-astra` $8 / $40,
  `openai/gpt-6-astra` $10 / $50.
- Tested with one call to Sonnet 5.5 at medium: 4.7 s, 66 / 356 tokens, $0.004.

Not done: `python/idea2/summarize.py` still prices every run at Kimi's rates (`PRICE_IN`,
`PRICE_OUT`); token counts are right, dollars will be wrong for Prime runs.

## 5. Kimi pilot from the AMG seed

`results/idea2/pilot-amg-channels128-precond-ours` (`kimi-k2.6:nothink`, `ours`, N = 128,
`--m 10`, 5 calls, ~$0.11, ~3 min per call). Seed validation score 2.614; no candidate
improved it:

| Call | Idea | Result |
|---|---|---|
| 1 | contrast-aware aggregation, extra fine smoothing | 2.894 (33 matvecs per iteration) |
| 2 | semi-coarsening along channels | failed loading: used `SparseMatrixCSC` |
| 3 | W-cycle with Krylov acceleration | failed: BoundsError |
| 4 | stronger smoothing + Krylov coarse solve | 2.780: iterations at 10⁸ 38 → 20, but 41 matvecs per iteration |
| 5 | energy-corrected coarse operator | rejected by the cost check (61 matvecs) |

The ideas are the right kind, and call 4 shows the high-contrast iterations can be halved;
the open question is whether that can be had at near-AMG cost. The failures are capability
failures, hence the decision to do the long Phase 2 runs with a stronger model.

## 6. Plan from here (Artemis)

1. Pilot with `prime:anthropic/claude-sonnet-5.5@medium`, same settings as the Kimi pilot
   (~30–45 min, < $1), to measure cost and time per call.
2. Phase 2: `ours` and `score_only`, 3 repeats each, 30 calls, N = 128, AMG seed, `--m 10`
   (~$25–30 on Artemis's credits). Possibly the same set with Kimi (~$5) as a weak-vs-strong
   model comparison.
3. Judge with `score_baselines.jl` against AMG-PCG (2.62–2.68 at N = 128); success is a test
   score below that. Then check a winner on a second family.

Command for a Phase 2 run (note the PATH: `search.py` starts the first `julia` on the PATH,
which must be the 1.11 of the Manifest; on Artemis's Mac that is juliaup's):

```
PATH="$HOME/.juliaup/bin:$PATH" caffeinate -i python/.venv/bin/python python/idea2/search.py \
    --family channels --N 128 --frame precond --mode ours \
    --model prime:anthropic/claude-sonnet-5.5@medium --iterations 30 \
    --seed precond_sa_amg.jl --m 10 --name channels128-amg-precond-ours-sonnet-r1
```

Steps 12–13 (Astra pilot and Phase 1a with a strong model) are still Alaina's and can use
the same engine: e.g. `--model prime:openai/gpt-6.2-astra@low`.

## 7. Update (2026-11-30 evening): the Sonnet pilot from the AMG seed beats AMG

`results/idea2/pilot-amg-channels128-precond-ours-sonnet` (`prime:anthropic/claude-sonnet-5.5@medium`,
`ours`, N = 128, `--m 10`, 5 calls, ~$0.26, 0 failed candidates). Validation 2.630 → 2.415,
best from call 3:
- **Call 2 made the gain:** instead of symmetric SOR before and after the coarse correction,
  one forward sweep before and one backward sweep after (still a symmetric preconditioner).
  Cost per iteration 17.5 → 11 matvecs; iterations rise slightly at low contrast and fall at
  high contrast, so total work falls at every contrast.
- Call 3 split the SOR weight per level (small gain); calls 4–5 resubmitted call 3's program.
- The report flagged the new per-level weight as "no effect"; Sonnet did not act on it.

**Rescored at N = 128 with `score_baselines.jl`** alongside all 30 Phase 1 best programs
(Kimi round 3 and Alaina's Sonnet step 13), one machine, `channels` test split:

| Method | Score | Iterations 10⁰ / 10⁴ / 10⁸ | Work 10⁰ / 10⁴ / 10⁸ (matvecs) | Cost per iteration | Prepare + setup |
|---|---|---|---|---|---|
| **Sonnet pilot, AMG seed** | **2.429** | 10 / 20 / 27 | 167 / 287 / 372 | 11.1 | 46 |
| Best Kimi program (`score_only`-r1) | 2.526 | | | 3.3 | 8 |
| Best Sonnet step-13 program (`llm_only`-sonnet-r3) | 2.561 | | | 3.8 | 10 |
| AMG-PCG, Ruge–Stüben | 2.623 | 6 / 13 / 14 | 264 / 445 / 471 | 24.9 | 108 |
| AMG-PCG, smoothed aggregation | 2.677 | 9 / 26 / 40 | 239 / 530 / 794 | 16.6 | 80 |
| Other Sonnet step-13 programs | 2.57–3.08 | | | 3.6–11 | 125–950 |

- **The pilot does ≈ 1.55× less work than the best AMG, at every contrast.** It is the only
  method well clear of AMG; 3 of the 15 Sonnet step-13 programs are just below AMG, the
  rest fall behind (exact coarse solves whose setup grows with the grid).
- **Caveat (unchanged):** if AMG alone is credited with its operation count, it scores
  ≈ 2.43–2.46, level with the pilot. The pilot's cost is also timed, and the hand-written
  SGS shows the same ~2× timing overhead as AMG, so the timed comparison is even-handed.
- **Noise:** timed costs vary between runs (some Kimi programs moved by up to ~0.1 from the
  earlier N = 128 table), so differences under ~0.1 are within noise.
- One 5-call run on one family: the long runs below are what make this a result.

**Plan from here (in parallel):**
- **Alaina:** step 13b (`--explore`, 3 modes × 5 repeats, Jacobi seed, N = 64).
- **Artemis:** step 16, `ours` and `score_only` × 3 repeats, 30 calls, AMG seed, N = 128,
  Sonnet 5.5 medium, **without** `--explore` (the command in section 6, with
  `prime:anthropic/claude-sonnet-5.5@medium`), ~$25–30. Judged with `score_baselines.jl`
  at N = 128; if a winner holds, check it on a second family.

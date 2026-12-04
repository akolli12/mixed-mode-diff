"""Prompts for the Idea 2 search loop.

The three modes see the same instructions and the same scores; they differ only in what
else they are told after each evaluation:
    llm_only     the LLM's own numbers are used as written; it sees the scores (AlphaEvolve-style)
    score_only   an optimizer tunes the numbers with exact gradients; the LLM also sees the
                 tuned values (Gallego / MadEvolve-style)
    ours         as score_only, plus the gradient report
"""

MODES = ("ours", "score_only", "llm_only")

FAMILIES = {
    "lognormal_exponential": "a lognormal random field, k = exp(σ φ) with φ a Gaussian random field "
                             "(exponential covariance); the contrast grows with σ²",
    "lognormal_gaussian": "a lognormal random field, k = exp(σ φ) with φ a smooth Gaussian random field; "
                          "the contrast grows with σ²",
    "channels": "thin meandering high-conductivity channels (k = 10^p) in a background of k = 1",
    "inclusions": "rectangular high-conductivity inclusions (k = 10^p) in a background of k = 1",
    "barriers": "thin low-conductivity barriers (k = 10^-p) in a background of k = 1",
    # Helmholtz (step 18): the medium's sound speed c
    "helmholtz_constant": "constant, c = 1",
    "helmholtz_layered": "layered: 4 to 8 gently curved layers with c between 1 and 3",
    "helmholtz_smooth": "a smooth random medium, c = 1 + 1.5 sigmoid(φ) with φ a Gaussian random field "
                        "(correlation length 0.1)",
    "helmholtz_inclusions": "a background of c = 2 with 8 to 25 slow circular scatterers (c = 1)",
}

INTERFACES = {
    "precond": """You write a PRECONDITIONER. A fixed flexible conjugate-gradient loop applies it.
Your code must define:
    setup(P, θ) -> S                 # anything precomputed from the problem (any type)
    precond!(z, r, P, S, θ)          # z = M⁻¹ r, written into z in place; return nothing
The preconditioner should approximate A⁻¹ and be (close to) symmetric positive definite.
Optionally also define
    prepare(P) -> C                  # work that does not depend on θ (see the rules)
in which case setup takes its result as well: setup(P, C, θ) -> S.""",
    "solver": """You write an ITERATIVE SOLVER, one iteration at a time.
Your code must define:
    init(P, θ) -> S                  # state carried between iterations (any type)
    step!(x, r, P, S, θ)             # one iteration: update x in place, given the current
                                     # residual r = b - A x (read-only); return nothing
The harness recomputes r after every step and starts from x = 0.
Optionally also define
    prepare(P) -> C                  # work that does not depend on θ (see the rules)
in which case init takes its result as well: init(P, C, θ) -> S.""",
}

SYSTEM = """You design iterative methods for linear systems from diffusion problems with highly variable coefficients.

The problem: -div(k grad u) = f on the unit square with u = 0 on the boundary, discretised with cell-centred finite volumes on an N x N grid (N = {N}). This gives A x = b with A sparse, symmetric positive definite and 5-point. The coefficient k is {family_description}. Standard methods (for example Jacobi- or incomplete-factorisation-preconditioned conjugate gradients) need many more iterations as the contrast grows.

The goal: a method that reaches |r|/|b| <= 1e-8 with as little work as possible, and whose work stays low as the contrast grows, on instances it has not seen. Work is counted in matrix-vector products with A, per problem: fixed + iterations x (1 + cost), where cost is the time of one call of your {fn} and fixed the time of prepare and {first} together (they run once per problem), each divided by the time of one matvec! (one matrix-vector product with A, about 5n operations). Fewer iterations only help if each iteration, and the work done before the first one, stays cheap.

{interface}

Inside your code you can use:
    P.N, P.n               grid size N and number of unknowns n = N^2; unknown (i, j) has index i + N*(j-1)
    P.k                    N x N matrix of cell coefficients
    P.tw, P.te, P.ts, P.tn N x N face transmissibilities to the west/east/south/north neighbour
                           (A's off-diagonal entries are their negatives; boundary faces use 2k)
    P.A, P.diag, P.b       the sparse matrix (SparseMatrixCSC), its diagonal, and the right-hand side
    matvec!(y, P, x)       y = A x
    LinearAlgebra          dot, norm, and dense linear algebra on small matrices

Tunable numbers: put every number you want tuned into the vector θ, and define
    const THETA0 = [...]           # starting values (Vector{{Float64}}, at most 20 entries)
    const LOWER = [...]            # lower bounds, same length
    const UPPER = [...]            # upper bounds, same length
    const THETA_NAMES = [...]      # a short name for each entry
{tuning_note}

Rules:
- Plain Julia with only Base and LinearAlgebra: no other packages (so no SparseArrays: store small sparse operators as dense matrices or index/value vectors), no sparse factorisations (lu, cholesky, ldlt of sparse matrices), no try/catch, no global mutable state, no printing or files.
- Automatic differentiation goes through everything except prepare, and it cannot go through computing matrix factorisations, inverses or decompositions (lu, cholesky, qr, eigen, svd, inv, \\). Compute all of these in prepare(P), which runs once per problem without differentiation and must not use θ. The other functions can use the results freely: apply a Cholesky factor F from prepare with ldiv!(y, F, x), or an inverse with mul!. An exact coarse solve this way (a coarse matrix built from P, factorised in prepare) is usually much stronger than a few iterations of a simple method. Never factorise or invert a matrix that depends on θ.
- The code must be differentiable with respect to θ by automatic differentiation (Enzyme): do not branch on values computed from θ, convert θ to integers, or sort by values that depend on θ.
- Programs whose {fn} costs more than {max_cost} matrix-vector products are rejected. Keep the cost of {fn} roughly linear in n: no dense matrices with n rows or columns (such as a dense n x n_c prolongation); store prolongations and restrictions as index or index/weight vectors and apply them with loops. Small dense matrices (a coarse space of up to a few hundred unknowns) are fine. prepare may precompute anything from P; its time counts as work, and it must finish within about a minute for all problems together.
- Methods are scored on several instances at each of these contrast levels: {levels}.

Reply with a short explanation of your idea (a few sentences), then the complete program in exactly one ```julia code block. Do not write drafts, alternatives or partial code blocks: only a complete program is used, and very long replies are cut off before they finish."""

# Helmholtz family (step 18): only the "precond" frame; a fixed restarted flexible GMRES applies it.
SYSTEM_HELMHOLTZ = """You design preconditioners for linear systems from the Helmholtz equation (time-harmonic waves).

The problem: -Δu - (ω/c(x))^2 u = f on the unit square, surrounded by a perfectly matched layer (PML) that absorbs outgoing waves, discretised with the 5-point stencil on a node grid with about 10 points per wavelength. The sound speed c is {family_description}. The frequency is given as the number of wavelengths across the domain; the grid grows with it. This gives A x = b with A sparse, 5-point, complex symmetric (A equals its transpose, not its conjugate transpose) and indefinite. Standard preconditioners (Jacobi, incomplete factorisations, standard multigrid applied to A) fail or need rapidly more iterations as the frequency grows. The shifted-Laplacian preconditioner (the same operator with k^2 replaced by (α + iβ) k^2, approximately inverted by multigrid) is the standard starting point, but its iterations still grow with the frequency.

The goal: a preconditioner with which the solver reaches |r|/|b| <= 1e-8 with as little work as possible, and whose work grows as little as possible with the frequency, on instances it has not seen. Work is counted in matrix-vector products with A, per problem: fixed + iterations x (1 + cost) + GMRES's own orthogonalisation, where cost is the time of one call of precond! and fixed the time of prepare and setup together (they run once per problem), each divided by the time of one matvec! (one matrix-vector product with A, about 5n complex operations). The orthogonalisation is the same for every method and grows with the number of iterations, so fewer iterations save it too. Fewer iterations only help if each iteration, and the work done before the first one, stays cheap.

You write a PRECONDITIONER. A fixed flexible GMRES loop (restarted every 30 iterations) applies it from the right, so it does not need to be symmetric, and it may be a different operator in every call.
Your code must define:
    setup(P, θ) -> S                 # anything precomputed from the problem (any type)
    precond!(z, r, P, S, θ)          # z ≈ A⁻¹ r, written into z in place; return nothing
r and z are Vector{{ComplexF64}}.
Optionally also define
    prepare(P) -> C                  # work that does not depend on θ (see the rules)
in which case setup takes its result as well: setup(P, C, θ) -> S.

Inside your code you can use:
    P.nt, P.n              nodes per side including the PML, and n = nt^2; node (i, j) has index i + nt*(j-1)
    P.N, P.h, P.npml       cells per side of the physical square (h = 1/N) and PML nodes on each side
    P.freq, P.omega        wavelengths across the domain at c = 1, and the angular frequency 2π freq
    P.c                    nt x nt matrix of sound speeds (including the PML, extended from the edge)
    P.A, P.diag, P.b       the sparse matrix (SparseMatrixCSC{{ComplexF64}}; it is symmetric, so its columns are its rows), its diagonal, and the right-hand side
    P.k2                   the diagonal of the k^2 term, including the PML stretching: A = L - Diagonal(k2) with L the (stretched) negative Laplacian, so replacing k^2 by (α + iβ) k^2 gives A + ((1 - α) - iβ) Diagonal(k2)
    matvec!(y, P, x)       y = A x
    LinearAlgebra          dense linear algebra on small matrices. For norms and inner products of complex vectors write loops (for example sqrt(sum(abs2, x))): LinearAlgebra's norm of a complex vector is unreliable on the machine that scores your program

Tunable numbers: put every number you want tuned into the vector θ (real numbers; complex coefficients are built from real entries, e.g. a shift (1 - α) - iβ), and define
    const THETA0 = [...]           # starting values (Vector{{Float64}}, at most 20 entries)
    const LOWER = [...]            # lower bounds, same length
    const UPPER = [...]            # upper bounds, same length
    const THETA_NAMES = [...]      # a short name for each entry
{tuning_note}

Rules:
- Plain Julia with only Base and LinearAlgebra: no other packages (so no SparseArrays: store small sparse operators as dense matrices or index/value vectors), no sparse factorisations (lu, cholesky, ldlt of sparse matrices), no try/catch, no global mutable state, no printing or files.
- Automatic differentiation goes through everything except prepare, and it cannot go through computing matrix factorisations, inverses or decompositions (lu, cholesky, qr, eigen, svd, inv, \\). Compute all of these in prepare(P), which runs once per problem without differentiation and must not use θ. The other functions can use the results freely (ldiv! with a factorisation, mul! with an inverse). Never call those on a matrix that depends on θ. A small dense matrix that depends on θ (up to a few hundred unknowns, such as a coarsest level) can instead be factorised with your own loops (Gaussian elimination), which is differentiated like any other code. Complex arithmetic is differentiated without problems.
- The code must be differentiable with respect to θ by automatic differentiation (Enzyme): do not branch on values computed from θ, convert θ to integers, or sort by values that depend on θ.
- Programs whose precond! costs more than {max_cost} matrix-vector products are rejected. Keep the cost of precond! roughly linear in n: no dense matrices with n rows or columns; store prolongations and restrictions as index or index/weight vectors and apply them with loops. Small dense matrices (up to a few hundred unknowns) are fine. prepare may precompute anything from P; its time counts as work, and it must finish within about a minute for all problems together.
- Methods are scored on several instances at each of these frequencies (wavelengths across the domain): {levels}.

Reply with a short explanation of your idea (a few sentences), then the complete program in exactly one ```julia code block. Do not write drafts, alternatives or partial code blocks: only a complete program is used, and very long replies are cut off before they finish."""

# --structural for Helmholtz: the diffusion rule talks about aggregates and symmetry.
STRUCTURAL_RULE_HELMHOLTZ = ("- Structure, not settings: changing the coarsest-level size, numbers of smoothing sweeps or "
                             "similar settings of the current design counts as tuning a standard method, not as a new "
                             "design. Spend your attempts on new components instead: how the coarse levels represent "
                             "waves, the smoother, how the shift varies (for example by level or by region), how the "
                             "coarse correction is computed or weighted. Keep the cost per iteration close to the "
                             "current one.")

TUNING_NOTES = {
    "llm_only": "Your THETA0 values are used exactly as written; nothing tunes them.",
    "score_only": "After you write the program, an optimizer tunes θ within [LOWER, UPPER] using exact gradients "
                  "of the training loss, so choose sensible ranges rather than exact values.",
    "ours": "After you write the program, an optimizer tunes θ within [LOWER, UPPER] using exact gradients "
            "of the training loss, so choose sensible ranges rather than exact values.",
}


MAX_COST = 50  # must match MAX_COST in julia/idea2/harness.jl
APPLIED = {"precond": "precond!", "solver": "step!"}
FIRST = {"precond": "setup", "solver": "init"}


# Added with search.py --explore; off by default. The two rules go into the system prompt of
# every mode; the note on converged tuning is part of the gradient report, so only `ours` sees it.
EXPLORE_RULE = ("- Explore: when the last few attempts have improved the score little, try a substantially "
                "different idea (for example a different coarse space, smoother or overall structure) instead of "
                "another small change to the current best program. Expose the new design's continuous choices "
                "(weights, thresholds, scalings) as entries of θ with honest ranges, so that tuning and its "
                "feedback can show which of them matter.")
BLEND_RULE = ("- Blend instead of choosing: where you are unsure between two components (for example two smoothers, "
              "two coarse spaces, or two ways to weight a correction), you may include both and combine them with a "
              "tunable weight, z = α·A + (1 − α)·B with α in θ and range [0, 1], or use separate weights per level or "
              "per region. Tuning then makes the choice; a weight that ends at 0 or 1 says which component to keep. "
              "Both components count towards the cost of each iteration, so remove the unused one afterwards.")


# Added with search.py --structural (Artemis's Phase 2 runs from the AMG seed); off by default.
# The starting program already matches the best-configured library AMG, so settings changes
# alone cannot make a defensible improvement; this asks for new components instead.
STRUCTURAL_RULE = ("- Structure, not settings: changing the coarsest-level size, strength thresholds, numbers of "
                   "smoothing sweeps or similar settings of the current design counts as tuning a standard method, "
                   "not as a new design. Spend your attempts on new components instead: how unknowns are grouped into "
                   "aggregates (for example along strongly connected, high-conductivity paths), how corrections are "
                   "interpolated between levels, how the coarse correction or the smoother works. Keep the program "
                   "symmetric and its cost per iteration close to the current one.")


def is_helmholtz(family):
    return family.startswith("helmholtz_")


def level_name(family):
    """What the levels results are grouped by are called in the prompts."""
    return "frequency (wavelengths)" if is_helmholtz(family) else "contrast level"


def system_prompt(mode, frame, family, N, levels, explore=False, structural=False):
    if is_helmholtz(family):
        assert frame == "precond", "Helmholtz has only the precond frame"
        text = SYSTEM_HELMHOLTZ.format(family_description=FAMILIES[family], tuning_note=TUNING_NOTES[mode],
                                       levels=", ".join(f"{lv:g}" for lv in levels), max_cost=MAX_COST)
    else:
        text = SYSTEM.format(N=N, family_description=FAMILIES[family], interface=INTERFACES[frame],
                             tuning_note=TUNING_NOTES[mode], levels=", ".join(f"{lv:g}" for lv in levels),
                             fn=APPLIED[frame], first=FIRST[frame], max_cost=MAX_COST)
    marker = "\n\nReply with a short explanation"
    if explore:
        assert text.count(marker) == 1
        text = text.replace(marker, "\n" + EXPLORE_RULE + "\n" + BLEND_RULE + marker)
    if structural:
        assert text.count(marker) == 1
        rule = STRUCTURAL_RULE_HELMHOLTZ if is_helmholtz(family) else STRUCTURAL_RULE
        text = text.replace(marker, "\n" + rule + marker)
    return text


def _scores_table(val, levels, level_name="contrast level"):
    rows = [f"Cost of one iteration: {1 + val['cost_per_iteration']:.1f} matrix-vector products "
            f"(1 for the fixed part + {val['cost_per_iteration']:.1f} for your code). Work before the first "
            f"iteration, once per problem: {val['prepare_cost'] + val['setup_cost']:.0f} matrix-vector products "
            f"(prepare {val['prepare_cost']:.0f}, setup or init {val['setup_cost']:.0f}).",
            f"{level_name} | median work (matrix-vector products) | median iterations to 1e-8 | converged "
            "| median |r|/|b| after the cap"]
    for lv in levels:
        k = f"{lv:g}"
        its = val["median_iterations_by_contrast"].get(k)
        work = val["median_work_by_contrast"].get(k)
        conv = val["converged_by_contrast"].get(k, 0)
        tot = val["problems_per_contrast"].get(k, 0)
        res = val["median_final_residual_by_contrast"].get(k)
        mark = "" if conv == tot else " (estimated: not all converged)"
        rows.append(f"{k} | {work:.0f} | {its:.0f}{mark} | {conv} of {tot} | {res:.1e}" if res is not None
                    else f"{k} | {work:.0f} | {its:.0f}{mark} | {conv} of {tot} | broke down")
    return "\n".join(rows)


def _tuned_values(ev):
    rows = []
    for name, start, val, lo, hi in zip(ev["names"], ev["theta0"], ev["theta"], ev["lower"], ev["upper"]):
        rows.append(f"  {name} = {val:.6g}   (you set {start:.6g}; range [{lo:.6g}, {hi:.6g}])")
    return "\n".join(rows)


def _tuning_converged(rep, loss_tol=0.02, move_tol=0.02):
    """Tuning changed the training loss by less than loss_tol and moved no value by more than
    move_tol of its range: the numbers are already near their best for this design."""
    start, tuned = rep.get("train_loss_start"), rep.get("train_loss_tuned")
    if start is None or tuned is None:          # a non-finite loss arrives as None
        return False
    try:
        moved = [abs(p["value"] - p["start"]) / max(p["upper"] - p["lower"], 1e-12) for p in rep["params"]]
    except (TypeError, KeyError):
        return False
    return abs(start - tuned) < loss_tol and max(moved, default=0.0) < move_tol


def _gradient_report(ev, explore=False, level_name="contrast level"):
    rep = ev["report"]
    lines = [f"Training loss (mean log10 |r|/|b| after a fixed number of iterations on training instances): "
             f"{rep['train_loss_start']:.3f} at your starting values -> {rep['train_loss_tuned']:.3f} after tuning."]
    lines.append("Per tuned value, at the tuned point (relative sensitivity: |d loss / d value| times its range, "
                 "scaled so the largest is 1):")
    for p in sorted(rep["params"], key=lambda p: -p["relative_sensitivity"]):
        notes = []
        if p["at_bound"] in ("lower", "upper"):
            notes.append(f"stuck at its {p['at_bound']} bound: the loss wants it to go further")
        if p["no_effect"]:
            notes.append("has no effect on the loss")
        direction = "increasing it would lower the loss" if p["grad_per_range"] < 0 else \
                    "decreasing it would lower the loss" if p["grad_per_range"] > 0 else ""
        lines.append(f"  {p['name']}: sensitivity {p['relative_sensitivity']:.2f}"
                     + (f"; {direction}" if direction and not p["no_effect"] else "")
                     + (f"; {'; '.join(notes)}" if notes else ""))
    by_level = rep["train_loss_by_contrast"]
    lines.append(f"Training loss by {level_name} (higher = worse): "
                 + ", ".join(f"{k}: {v:.2f}" for k, v in sorted(by_level.items(), key=lambda kv: float(kv[0]))))
    chk = rep.get("gradient_check")
    if chk and not chk["agrees"]:
        lines.append(f"Warning: the gradient for {chk['param']} disagrees with finite differences "
                     f"({chk['enzyme']:.3g} vs {chk['finite_difference']:.3g}), so the program may not be smooth in θ.")
    if explore and _tuning_converged(rep):
        lines.append("Tuning has converged: it changed the training loss by less than 0.02 and moved no value by more "
                     "than 2% of its range, so the numbers are already near their best for this design. Further gains "
                     "must come from changing the structure, not the numbers.")
    return "\n".join(lines)


def user_prompt(mode, parent, levels, last_failure=None, history=None, explore=False, level_name="contrast level"):
    """parent: the best program so far (code plus its evaluation)."""
    ev = parent["eval"]
    parts = [f"Current best program (score {ev['val']['score']:.3f} = mean log10 work in matrix-vector products; "
             "lower is better):",
             f"```julia\n{parent['code'].strip()}\n```",
             "Validation results (instances not used for tuning):",
             _scores_table(ev["val"], levels, level_name)]
    if mode in ("score_only", "ours"):
        parts += ["Values of θ after tuning (a good starting point for THETA0):", _tuned_values(ev)]
    if mode == "ours":
        parts += ["Gradient report from tuning:", _gradient_report(ev, explore, level_name)]
    if history:
        parts.append("Earlier attempts (score, or the stage where it failed): " + "; ".join(history[-8:]))
    if last_failure:
        parts.append(f"Your previous program failed while {last_failure['stage']}:\n{last_failure['error'][:1200]}")
    parts.append("Write an improved program: a few sentences on the idea, then the complete program in exactly one "
                 "```julia code block.")
    return "\n\n".join(parts)

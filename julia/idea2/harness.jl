# Idea 2 harness: evaluates one LLM-written solver candidate on high-contrast diffusion.
#
# A candidate is Julia source defining its tunable numbers and one of two interfaces
# ("frames"); the LLM writes the candidate, this file does everything else:
#
#   frame "precond": the LLM writes a preconditioner; flexible CG around it is fixed.
#       THETA0, LOWER, UPPER :: Vector{Float64}   tunable numbers and their bounds
#       THETA_NAMES          :: Vector{String}    (optional) a name per number
#       setup(P, θ) -> S                          anything precomputed from the problem
#       precond!(z, r, P, S, θ)                   z = M⁻¹ r, in place
#
#   frame "solver": the LLM writes the whole iteration.
#       THETA0, LOWER, UPPER, THETA_NAMES          as above
#       init(P, θ) -> S                            state carried between iterations
#       step!(x, r, P, S, θ)                       one iteration: update x in place, given
#                                                  the current residual r = b - A x
#
#   Both frames may also define prepare(P) -> C: work that does not depend on θ
#   (factorisations, inverses, eigenvectors, coarse spaces). It runs once per problem
#   OUTSIDE automatic differentiation, because Enzyme has no derivative rules for most
#   LAPACK calls (e.g. the LU behind inv), even when their inputs do not depend on θ.
#   When prepare is defined, setup/init take its result as a second argument:
#   setup(P, C, θ) / init(P, C, θ). Internally every candidate is called that way; for one
#   without prepare, C = nothing and an adapter drops it.
#
# P is a DiffusionProblem (below). Training loss: mean over training instances of
# log10(‖r_m‖/‖b‖) after m iterations, differentiated with Enzyme. Evaluation: iterations
# to ‖r‖/‖b‖ ≤ TOL, per contrast level, and the WORK this takes, in matvec! equivalents:
# fixed + iterations × (1 + cost), where cost is the time of one precond!/step! call and
# fixed the time of prepare plus setup/init (both once per problem), each divided by the
# time of one matvec!. The selection score is mean log10 work, so a method cannot win by
# making each iteration, or its setup, as expensive as a direct solve.

using Enzyme
using LinearAlgebra
using MMDData
using Printf
using SparseArrays
using Statistics

const TOL = 1e-8

# One BLAS thread: candidates' dense products (mul!, ldiv!) would otherwise run multithreaded
# while matvec! does not, which makes dense work look cheaper than it is and makes the cost
# measurement depend on how busy the machine is (several runs at once share the cores).
LinearAlgebra.BLAS.set_num_threads(1)
const MAX_COST = 50.0        # a candidate whose precond!/step! costs more matvec!s than this is rejected

# ---------------------------------------------------------------- problems

"""One linear system A x = b from the diffusion datasets, in the form candidates see."""
struct DiffusionProblem
    N::Int                       # grid is N x N cells; unknown (i, j) is i + N*(j-1)
    n::Int                       # number of unknowns, N^2
    k::Matrix{Float64}           # cell diffusion coefficients (N x N)
    tw::Matrix{Float64}          # face transmissibilities to the west/east/south/north
    te::Matrix{Float64}          # neighbour (boundary faces: 2k); A's off-diagonals are
    ts::Matrix{Float64}          # their negatives and its diagonal their sum
    tn::Matrix{Float64}
    A::SparseMatrixCSC{Float64,Int}
    diag::Vector{Float64}
    b::Vector{Float64}
    contrast::Float64            # log10 contrast (binary families) or sigma^2 (lognormal)
end

function transmissibilities(k)
    N = size(k, 1)
    hm(a, c) = 2a * c / (a + c)
    tw = similar(k); te = similar(k); ts = similar(k); tn = similar(k)
    for j in 1:N, i in 1:N
        tw[i, j] = i > 1 ? hm(k[i-1, j], k[i, j]) : 2k[i, j]
        te[i, j] = i < N ? hm(k[i+1, j], k[i, j]) : 2k[i, j]
        ts[i, j] = j > 1 ? hm(k[i, j-1], k[i, j]) : 2k[i, j]
        tn[i, j] = j < N ? hm(k[i, j+1], k[i, j]) : 2k[i, j]
    end
    return tw, te, ts, tn
end

function make_problem(ds, s, level)
    A, b, k = startswith(ds.family, "lognormal") ? diffusion_instance(ds, s; sigma2 = level) :
                                                    diffusion_instance(ds, s; p = level)
    tw, te, ts, tn = transmissibilities(k)
    return DiffusionProblem(ds.N, ds.N^2, k, tw, te, ts, tn, A, Vector(diag(A)), b, Float64(level))
end

"""Problems for the given instances (1-based) at every level of `levels`."""
function load_problems(datadir, family, N, split, instances, levels)
    startswith(family, "helmholtz_") && return load_helmholtz_problems(datadir, family, split, instances, levels)
    ds = load_diffusion(joinpath(datadir, "diffusion_$(family)_N$(N)_$(split).h5"))
    return [make_problem(ds, s, lv) for lv in levels for s in instances]
end

contrast_levels(datadir, family, N) = begin
    startswith(family, "helmholtz_") && return helmholtz_levels(datadir, family)   # frequencies
    ds = load_diffusion(joinpath(datadir, "diffusion_$(family)_N$(N)_train.h5"))
    startswith(family, "lognormal") ? Float64.(ds.sigma2) : Float64.(ds.contrast_exponents)
end

# ---------------------------------------------------------------- helpers for candidates

"""y = A x for the problem's matrix, written with loops so Enzyme differentiates it."""
function matvec!(y::AbstractVector, P::DiffusionProblem, x::AbstractVector)
    fill!(y, 0)
    colptr, rowval, nzval = P.A.colptr, P.A.rowval, P.A.nzval
    @inbounds for j in 1:P.n
        xj = x[j]
        for q in colptr[j]:(colptr[j+1]-1)
            y[rowval[q]] += nzval[q] * xj
        end
    end
    return y
end

level(P::DiffusionProblem) = P.contrast        # the axis results are grouped by (Helmholtz: frequency)
iteration_overhead(P::DiffusionProblem, e) = 0.0   # extra work per run beyond iterations × (1 + cost)

include("helmholtz.jl")                        # Helmholtz family (step 18): problems, GMRES

# ---------------------------------------------------------------- running a candidate

"""Relative residual after m iterations of flexible CG with the candidate preconditioner."""
function run_precond(setup_f, precond_f, P::DiffusionProblem, C, θ, m::Int)
    S = setup_f(P, C, θ)
    n = P.n
    x = zeros(n); r = copy(P.b); z = zeros(n); Ap = zeros(n)
    precond_f(z, r, P, S, θ)
    p = copy(z)
    rz = dot(r, z)
    bn = norm(P.b)
    for _ in 1:m
        matvec!(Ap, P, p)
        α = rz / dot(p, Ap)
        x .+= α .* p
        r .-= α .* Ap
        znew = zeros(n)
        precond_f(znew, r, P, S, θ)
        rznew = dot(r, znew)
        β = (rznew - dot(r, z)) / rz          # flexible (Polak–Ribière) β
        p .= znew .+ β .* p
        z = znew
        rz = rznew
    end
    return norm(r) / bn
end

"""Relative residual after m iterations of the candidate's own iteration."""
function run_solver(init_f, step_f, P::DiffusionProblem, C, θ, m::Int)
    S = init_f(P, C, θ)
    x = zeros(P.n); r = copy(P.b); Ax = zeros(P.n)
    for _ in 1:m
        step_f(x, r, P, S, θ)
        matvec!(Ax, P, x)
        r .= P.b .- Ax
    end
    return norm(r) / norm(P.b)
end

problem_loss(runner, f1, f2, P, C, θ, m) = log10(runner(f1, f2, P, C, θ, m) + 1e-30)

"""(iterations to ‖r‖/‖b‖ ≤ TOL or maxit + 1 if not reached, relative residual at the end).
A breakdown (non-finite residual) returns (maxit + 1, Inf)."""
function iterations_precond(setup_f, precond_f, P, C, θ, maxit)
    S = setup_f(P, C, θ)
    n = P.n
    x = zeros(n); r = copy(P.b); z = zeros(n); Ap = zeros(n); znew = zeros(n)
    precond_f(z, r, P, S, θ)
    p = copy(z); rz = dot(r, z); bn = norm(P.b)
    res = 1.0
    for it in 1:maxit
        matvec!(Ap, P, p)
        α = rz / dot(p, Ap)
        x .+= α .* p; r .-= α .* Ap
        res = norm(r) / bn
        isfinite(res) || return (maxit + 1, Inf)
        res <= TOL && return (it, res)
        precond_f(znew, r, P, S, θ)
        rznew = dot(r, znew)
        β = (rznew - dot(r, z)) / rz
        p .= znew .+ β .* p
        z, znew = znew, z
        rz = rznew
    end
    return (maxit + 1, res)
end

function iterations_solver(init_f, step_f, P, C, θ, maxit)
    S = init_f(P, C, θ)
    x = zeros(P.n); r = copy(P.b); Ax = zeros(P.n); bn = norm(P.b)
    res = 1.0
    for it in 1:maxit
        step_f(x, r, P, S, θ)
        matvec!(Ax, P, x)
        r .= P.b .- Ax
        res = norm(r) / bn
        isfinite(res) || return (maxit + 1, Inf)
        res <= TOL && return (it, res)
    end
    return (maxit + 1, res)
end

"""Iterations a run needed, or for one that hit maxit, the iterations it would need at
the convergence rate it showed (capped at 100 maxit; no progress or a breakdown counts
as the cap)."""
function effective_iterations(its, res, maxit)
    its <= maxit && return Float64(its)
    (isfinite(res) && res < 1) || return 100.0 * maxit
    return min(maxit * log10(TOL) / log10(res), 100.0 * maxit)
end

"""Seconds per call of f(), timed over enough calls to take at least `target` seconds."""
function seconds_per_call(f; target = 0.01)
    k = 1
    while true
        t = @elapsed for _ in 1:k
            f()
        end
        (t >= target || k >= 2^16) && return t / k
        k *= 2
    end
end

"""Seconds per matvec! on problem P (minimum over `reps` timings)."""
function matvec_seconds(P; reps = 3)
    T = eltype(P.b)                              # Float64 (diffusion) or ComplexF64 (Helmholtz)
    x = randn(T, P.n); y = zeros(T, P.n)
    mv() = matvec!(y, P, x)
    mv()
    return minimum(seconds_per_call(mv) for _ in 1:reps)
end

"""Cost of one call of the candidate's precond! / step! on problem P, in matvec! equivalents:
time per call divided by time per matvec!, both timed back to back in this process (so the
ratio is much less sensitive to machine load than either time), alternating, minimum
over `reps` repeats. Stops early once the cost is clearly above `limit`. The fixed part of an
iteration (one matvec! plus a few vector operations in CG or the residual update) is
counted as 1 by the caller."""
function cost_per_iteration(c, θ, P; reps = 5, limit = Inf)   # c::Candidate (defined below)
    C = prepared(c, P)
    S = c.f1(P, C, θ)
    T = eltype(P.b)
    x = randn(T, P.n); y = zeros(T, P.n); yv = zeros(T, P.n); xs = zeros(T, P.n)
    mv() = matvec!(yv, P, x)
    app = c.frame == "precond" ? (() -> c.f2(y, x, P, S, θ)) : (() -> c.f2(xs, x, P, S, θ))
    mv(); app()                                     # compile and warm up
    # the two timings alternate, so both see the same machine conditions; minimum of each
    t_mv, t_app = Inf, Inf
    for _ in 1:reps
        t_mv = min(t_mv, seconds_per_call(mv; target = 0.02))
        t_app = min(t_app, seconds_per_call(app; target = 0.02))
        t_app / t_mv > 3 * limit && break           # clearly too expensive: no need to repeat
    end
    return t_app / t_mv
end

"""Fixed work per problem, in matvec! equivalents: prepare (the median of its recorded
times over `probs`, so the first call's compilation does not count) plus one setup/init
call (timed warm)."""
function fixed_cost(c, θ, probs)
    for P in probs
        prepared(c, P)
    end
    t_mv = matvec_seconds(first(probs))
    t_prep = median([c.prep_time[P] for P in probs])
    P = first(probs); C = prepared(c, P)
    t_setup = seconds_per_call(() -> c.f1(P, C, θ))
    return (prepare = t_prep / t_mv, setup = t_setup / t_mv)
end

"""Fixed work per problem when the problems differ in size (Helmholtz: the grid grows with the
frequency): for each size, prepare (median over the problems of that size) and one warm setup
call, in matvec! equivalents of that size. Returns n => (prepare, setup)."""
function fixed_cost_by_size(c, θ, probs)
    for P in probs
        prepared(c, P)
    end
    out = Dict{Int,NamedTuple{(:prepare, :setup),Tuple{Float64,Float64}}}()
    for n in unique(P.n for P in probs)
        ps = [P for P in probs if P.n == n]
        P = first(ps); C = prepared(c, P)
        t_mv = matvec_seconds(P)
        t_prep = median([c.prep_time[Q] for Q in ps])
        t_setup = seconds_per_call(() -> c.f1(P, C, θ))
        out[n] = (prepare = t_prep / t_mv, setup = t_setup / t_mv)
    end
    return out
end

# ---------------------------------------------------------------- loading a candidate

struct Candidate
    frame::String
    f1::Function                 # setup / init, always called as f1(P, C, θ)
    f2::Function                 # precond! / step!
    prep::Function               # prepare(P) -> C, or P -> nothing if the code has none
    cache::IdDict{Any,Any}       # prepare's result per problem, computed once
    prep_time::IdDict{Any,Float64}  # seconds prepare took per problem
    theta0::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    names::Vector{String}
    mod::Module                  # keeps the loaded code alive (nothing else references the module)
end

const LOADED_MODULES = Module[]   # rooted for the life of the process, so the GC never frees them

const CANDIDATE_PRELUDE = """
using LinearAlgebra
import Main: DiffusionProblem, HelmholtzProblem, matvec!
"""

"""Whether some method of f takes exactly k positional arguments (argument types are not checked)."""
takes_args(f, k) = any(meth -> meth.nargs - 1 == k && !meth.isva, Base.invokelatest(methods, f))

function load_candidate(code::String, frame::String)
    mod = Module(:Candidate)
    push!(LOADED_MODULES, mod)
    Base.include_string(mod, CANDIDATE_PRELUDE * code, "candidate.jl")
    need = frame == "precond" ? (:setup, :precond!) : (:init, :step!)
    for s in (:THETA0, :LOWER, :UPPER, need...)
        Base.invokelatest(isdefined, mod, s) || error("the code must define `$s` for the $frame interface")
    end
    θ0 = Float64.(collect(Base.invokelatest(getfield, mod, :THETA0)))
    lo = Float64.(collect(Base.invokelatest(getfield, mod, :LOWER)))
    hi = Float64.(collect(Base.invokelatest(getfield, mod, :UPPER)))
    length(θ0) == length(lo) == length(hi) || error("THETA0, LOWER and UPPER must have the same length")
    all(lo .<= hi) || error("every LOWER must be ≤ the matching UPPER")
    all(lo .<= θ0 .<= hi) || error("THETA0 must lie within [LOWER, UPPER]")
    names = Base.invokelatest(isdefined, mod, :THETA_NAMES) ? String.(collect(Base.invokelatest(getfield, mod, :THETA_NAMES))) :
                                           ["θ[$i]" for i in eachindex(θ0)]
    length(names) == length(θ0) || (names = ["θ[$i]" for i in eachindex(θ0)])
    f1 = Base.invokelatest(getfield, mod, need[1])
    if Base.invokelatest(isdefined, mod, :prepare)
        prep = Base.invokelatest(getfield, mod, :prepare)
        takes_args(f1, 3) ||
            error("the code defines prepare(P), so `$(need[1])` must take three arguments: $(need[1])(P, C, θ)")
        f1_3 = f1
    else
        prep = P -> nothing
        takes_args(f1, 2) ||
            error("`$(need[1])` must take (P, θ), or (P, C, θ) together with a prepare(P) function")
        f1_3 = (P, C, θ) -> f1(P, θ)
    end
    return Candidate(frame, f1_3, Base.invokelatest(getfield, mod, need[2]), prep, IdDict{Any,Any}(), IdDict{Any,Float64}(),
                     θ0, lo, hi, names, mod)
end

"""prepare's result for problem P, computed once per candidate and problem, outside AD.
The time it took is kept in c.prep_time, for the work count."""
function prepared(c::Candidate, P)
    haskey(c.cache, P) && return c.cache[P]
    t0 = time()
    C = Base.invokelatest(c.prep, P)
    c.prep_time[P] = time() - t0
    c.cache[P] = C
    return C
end

runner(c::Candidate) = c.frame == "precond" ? run_precond : run_solver
counter(c::Candidate) = c.frame == "precond" ? iterations_precond : iterations_solver

# ---------------------------------------------------------------- loss, gradient, tuning

"""Per-problem losses and the gradient of their mean with respect to θ (Enzyme)."""
function loss_and_grad(c::Candidate, θ::Vector{Float64}, probs, m)
    run = runner(c)
    g = zeros(length(θ))
    losses = zeros(length(probs))
    for (i, P) in enumerate(probs)
        C = prepared(c, P)                      # outside autodiff: passed as a constant
        dθ = zeros(length(θ))
        _, val = autodiff(set_runtime_activity(ReverseWithPrimal), problem_loss, Active,
                          Const(run), Const(c.f1), Const(c.f2), Const(P), Const(C),
                          Duplicated(copy(θ), dθ), Const(m))
        losses[i] = val
        g .+= dθ ./ length(probs)
    end
    return losses, g
end

mean_loss(c, θ, probs, m) = mean(problem_loss(runner(c), c.f1, c.f2, P, prepared(c, P), θ, m) for P in probs)

"""Projected Adam in normalized coordinates u = (θ - LOWER) / (UPPER - LOWER) ∈ [0, 1]."""
function tune(c::Candidate, probs, m; steps = 25, lr = 0.05)
    span = c.upper .- c.lower
    free = span .> 0
    θ = copy(c.theta0)
    losses, g = loss_and_grad(c, θ, probs, m)
    L = mean(losses)
    history = [L]
    best = (θ = copy(θ), L = L, g = copy(g), losses = losses)
    g_start = copy(g)
    isfinite(L) && all(isfinite, g) || return best, history, g_start
    u = zeros(length(θ)); u[free] .= (θ[free] .- c.lower[free]) ./ span[free]
    mom = zeros(length(θ)); vel = zeros(length(θ))
    for t in 1:steps
        gu = g .* span
        mom .= 0.9 .* mom .+ 0.1 .* gu
        vel .= 0.999 .* vel .+ 0.001 .* gu .^ 2
        step = lr .* (mom ./ (1 - 0.9^t)) ./ (sqrt.(vel ./ (1 - 0.999^t)) .+ 1e-12)
        u[free] .= clamp.(u[free] .- step[free], 0.0, 1.0)
        θ = c.lower .+ u .* span
        losses, g = loss_and_grad(c, θ, probs, m)
        L = mean(losses)
        push!(history, L)
        if !(isfinite(L) && all(isfinite, g))     # step went somewhere broken: go back, slow down
            θ = copy(best.θ); u[free] .= (θ[free] .- c.lower[free]) ./ span[free]
            lr /= 2
            losses, g = best.losses, best.g
            continue
        end
        L < best.L && (best = (θ = copy(θ), L = L, g = copy(g), losses = losses))
    end
    return best, history, g_start
end

# ---------------------------------------------------------------- gradient report

function gradient_report(c::Candidate, best, history, g_start, probs, m)
    span = c.upper .- c.lower
    gu = best.g .* span                         # gradient per unit of each parameter's range
    scale = maximum(abs.(gu); init = 0.0)
    params = []
    for i in eachindex(best.θ)
        at = span[i] == 0 ? "fixed" :
             best.θ[i] <= c.lower[i] + 0.01span[i] ? "lower" :
             best.θ[i] >= c.upper[i] - 0.01span[i] ? "upper" : nothing
        push!(params, Dict("name" => c.names[i], "value" => best.θ[i], "start" => c.theta0[i],
                           "lower" => c.lower[i], "upper" => c.upper[i],
                           "grad_per_range" => gu[i],
                           "relative_sensitivity" => scale > 0 ? abs(gu[i]) / scale : 0.0,
                           "at_bound" => at,
                           "no_effect" => abs(g_start[i] * span[i]) < 1e-9 && abs(gu[i]) < 1e-9))
    end
    by_level = Dict{String,Float64}()
    for (P, L) in zip(probs, best.losses)
        key = @sprintf("%g", level(P))
        by_level[key] = get(by_level, key, 0.0) + L
    end
    counts = Dict(k => count(P -> @sprintf("%g", level(P)) == k, probs) for k in keys(by_level))
    for k in keys(by_level); by_level[k] /= counts[k]; end
    # Enzyme vs central finite differences on the most sensitive parameter.
    check = nothing
    i = argmax(abs.(gu))
    if span[i] > 0
        h = 1e-4 * span[i]
        θp = copy(best.θ); θp[i] += h; θm = copy(best.θ); θm[i] -= h
        fd = (mean_loss(c, θp, probs, m) - mean_loss(c, θm, probs, m)) / (2h)
        ad = best.g[i]
        rel = abs(ad - fd) / max(abs(fd), abs(ad), 1e-12)
        check = Dict("param" => c.names[i], "enzyme" => ad, "finite_difference" => fd,
                     "relative_difference" => rel, "agrees" => rel < 0.05)
    end
    return Dict("train_loss_start" => history[1], "train_loss_tuned" => best.L,
                "tuning_history" => history, "params" => params,
                "train_loss_by_contrast" => by_level, "gradient_check" => check)
end

# ---------------------------------------------------------------- evaluation

function evaluate_iterations(c::Candidate, θ, probs, maxit)
    count_f = counter(c)
    # cost per iteration: the mean over the first and last problem (lowest and highest contrast)
    cost = mean(cost_per_iteration(c, θ, P) for P in unique([first(probs), last(probs)]))
    eff = Dict{String,Vector{Float64}}()
    probs_of = Dict{String,Vector{Any}}()       # the problems behind eff[key], in the same order
    resid = Dict{String,Vector{Float64}}()
    converged = Dict{String,Int}()
    t0 = time()
    total_its = 0
    for P in probs
        its, res = count_f(c.f1, c.f2, P, prepared(c, P), θ, maxit)
        key = @sprintf("%g", level(P))
        total_its += min(its, maxit)
        push!(get!(eff, key, Float64[]), effective_iterations(its, res, maxit))
        push!(get!(probs_of, key, Any[]), P)
        push!(get!(resid, key, Float64[]), res)
        converged[key] = get(converged, key, 0) + (its <= maxit)
    end
    seconds = time() - t0
    # Selection score: mean log10 work = fixed + effective iterations × (1 + cost), in
    # matvec! equivalents (lower is better). The iteration-only score is kept for comparison.
    # (Helmholtz adds GMRES's orthogonalisation via iteration_overhead; 0 for diffusion.)
    if allequal(P.n for P in probs)
        fixed = fixed_cost(c, θ, probs)
        fixed_of = P -> fixed.prepare + fixed.setup
    else                                        # sizes differ: fixed work per size, reported for the largest
        by_size = fixed_cost_by_size(c, θ, probs)
        fixed = by_size[maximum(keys(by_size))]
        fixed_of = P -> by_size[P.n].prepare + by_size[P.n].setup
    end
    work = Dict(k => [fixed_of(P) + e * (1 + cost) + iteration_overhead(P, e) for (P, e) in zip(probs_of[k], v)]
                for (k, v) in eff)
    iteration_score = mean(log10(e) for v in values(eff) for e in v)
    score = mean(log10(w) for v in values(work) for w in v)
    return Dict("median_iterations_by_contrast" => Dict(k => median(v) for (k, v) in eff),
                "median_work_by_contrast" => Dict(k => median(v) for (k, v) in work),
                "cost_per_iteration" => cost, "iteration_score" => iteration_score,
                "prepare_cost" => fixed.prepare, "setup_cost" => fixed.setup,
                "converged_by_contrast" => converged,
                "problems_per_contrast" => Dict(k => length(v) for (k, v) in eff),
                "median_final_residual_by_contrast" => Dict(k => median(v) for (k, v) in resid),
                "failed" => sum(length(v) for v in values(eff)) - sum(values(converged)),
                "maxit" => maxit, "score" => score,
                "effective_iterations" => eff,          # per problem, for rescoring (score_baselines.jl)
                "seconds_per_iteration" => seconds / max(total_its, 1))
end

# Scores standard preconditioners and finished search runs on the test split, in the same
# work units as the search (docs/idea2_runs.md, steps 4 and 14). Every method goes through
# the harness's own evaluate_iterations: flexible CG, ‖r‖/‖b‖ ≤ 1e-8, cap maxit (extrapolated
# past it), work = prepare + setup + iterations × (1 + cost), in matvec! equivalents timed on
# this machine. AMG's hierarchy is built in prepare, so its setup counts as fixed work.
#
# Two scores per method:
#   score          cost per iteration timed against matvec! (the search's own rule);
#   counted score  cost per iteration counted: one pass over a sparse matrix's nonzeros (a
#                  multiply-add each) = its nnz, dense coarse solves = nc², in units of
#                  nnz(A). Prepare + setup stay timed in both. Counted only where the cycle
#                  is known: library AMG, Jacobi, SGS, and programs built on the AMG seed
#                  (julia/idea2/seeds/precond_sa_amg.jl: levels with ptr/pp, V-cycle, sweeps
#                  per level = number of sor!( calls in precond!). Others show "–".
#
# Baselines: Jacobi-PCG, symmetric Gauss–Seidel-PCG, and AMG-PCG from AlgebraicMultigrid.jl:
# the two library defaults (smoothed aggregation and Ruge–Stüben, one V-cycle, symmetric
# Gauss–Seidel; the same defaults as pyamg) plus a sweep of settings (strength threshold,
# smoother sweeps, V/W-cycle, coarsest-level size max_coarse) so the best-configured AMG can be
# reported (SWEEP=coarse: only the max_coarse variants). Runs: each run
# folder's best program with its tuned θ, and each distinct tuned starting program (for the
# AMG seed this is "tuned AMG": the seed after Enzyme tuning only, no LLM edits).
#
# AlgebraicMultigrid lives in its own environment (julia/idea2/baselines) so the main
# Manifest is unchanged; stack it on the load path:
#
#   JULIA_LOAD_PATH="@:$PWD/julia/idea2/baselines:@stdlib" julia --project=julia \
#       julia/idea2/score_baselines.jl channels 64 results/idea2/channels64-precond-*-r*
#
# Writes results/idea2/baselines-work/<family><N><TAG>.json and .md (TAG from the
# environment, default empty). SWEEP=0 in the environment scores only the two AMG defaults.

include("harness.jl")
using AlgebraicMultigrid
using JSON

const DATADIR = joinpath(@__DIR__, "..", "..", "data", "diffusion")
const OUTDIR = joinpath(@__DIR__, "..", "..", "results", "idea2", "baselines-work")
const MAXIT = 500                      # the search's cap (search.py --maxit)

"""A fixed preconditioner as a harness Candidate (no tunable numbers)."""
fixed_candidate(prep, apply) = Candidate("precond", (P, C, θ) -> C, apply, prep, IdDict{Any,Any}(),
                                         IdDict{Any,Float64}(), Float64[], Float64[], Float64[], String[], Main)

amg_apply!(z, r, P, S, θ) = (ldiv!(z, S, r); nothing)

"""z = (D + U)⁻¹ D (D + L)⁻¹ r: one symmetric Gauss–Seidel sweep. A is symmetric, so row i's
entries are column i's."""
function sgs_apply!(z, r, P, S, θ)
    colptr, rowval, nzval, d = P.A.colptr, P.A.rowval, P.A.nzval, P.diag
    @inbounds for i in 1:P.n
        s = r[i]
        for q in colptr[i]:(colptr[i+1]-1)
            j = rowval[q]
            j < i && (s -= nzval[q] * z[j])
        end
        z[i] = s / d[i]
    end
    @inbounds for i in P.n:-1:1
        s = d[i] * z[i]
        for q in colptr[i]:(colptr[i+1]-1)
            j = rowval[q]
            j > i && (s -= nzval[q] * z[j])
        end
        z[i] = s / d[i]
    end
    return nothing
end

jacobi_apply!(z, r, P, S, θ) = (z .= r ./ P.diag; nothing)

# ---------------------------------------------------------------- operation counts

"""Counted cost of one library AMG cycle in units of nnz(A): per level, `sweeps` smoother
passes over A, one residual (A), restriction (R) and prolongation (P); γ = 1 (V) or 2 (W)
visits of the next level; dense pseudo-inverse on the coarsest level (nc²)."""
function amg_ops(ml, sweeps, γ)
    function level(l)
        l > length(ml.levels) && return Float64(size(ml.final_A, 1))^2
        L = ml.levels[l]
        return (sweeps + 1) * nnz(L.A) + nnz(L.R) + nnz(L.P) + γ * level(l + 1)
    end
    return level(1)
end

"""Passes over the level matrix (A, loops over `.ptr`) and the prolongation (P, loops over
`.pp`) made by one call of each function in `code`, following calls between functions."""
function pass_counts(code)
    bodies = Dict(m[1] => m[2] for m in eachmatch(r"^function (\w+!?)\(.*?\n(.*?)^end"ms, code))
    memo = Dict{String,Tuple{Int,Int}}()
    function passes(f, depth = 0)
        haskey(memo, f) && return memo[f]
        (depth > 10 || !haskey(bodies, f)) && return (0, 0)
        b = bodies[f]
        a = count(r"for q in L\.ptr\[", b); p = count(r"for q in L\.pp\[|q in L\.pp\[", b)
        for g in keys(bodies)
            g == f && continue
            n = count(Regex("(?<![\\w.])" * replace(g, "!" => "\\!") * "\\("), b)
            n == 0 && continue
            ga, gp = passes(g, depth + 1)
            a += n * ga; p += n * gp
        end
        return memo[f] = (a, p)
    end
    return passes("precond!")
end

"""Counted cost of one V-cycle of a program built on the AMG seed (levels stored with
ptr/pp, dense coarsest solve): per level, (passes over A) × nnz(A_l) + (passes over P) ×
nnz(P_l), plus nc² for the coarsest solve; or nothing if the program does not have that
structure. Vector updates are not counted, as for library AMG."""
function seed_ops(c, code, P)
    occursin("function precond!", code) || return nothing
    a, p = pass_counts(code)
    a == 0 && return nothing
    C = prepared(c, P)
    (C isa NamedTuple && haskey(C, :levels) && haskey(C, :nc)) || return nothing
    isempty(C.levels) && return nothing
    all(L -> L isa NamedTuple && haskey(L, :ptr) && haskey(L, :pp), C.levels) || return nothing
    ops = sum(a * (L.ptr[end] - 1) + p * (L.pp[end] - 1) for L in C.levels)
    return (ops + Float64(C.nc)^2) / (P.A.colptr[end] - 1)
end

# ---------------------------------------------------------------- baselines

gs(kind, iter) = kind == :sym ? GaussSeidel(SymmetricSweep(), iter) :
                 kind == :fwd ? GaussSeidel(ForwardSweep(), iter) : GaussSeidel(BackwardSweep(), iter)
sweeps_of(kind, iter) = (kind == :sym ? 2 : 1) * iter

"""Library AMG configuration: (label, builder of the hierarchy, cycle γ, smoother sweeps)."""
function amg_config(label, method, strength; pre = :sym, post = :sym, iter = 1, γ = 1, max_coarse = 10)
    build = A -> method == :sa ?
        smoothed_aggregation(A; strength = SymmetricStrength(strength), max_coarse = max_coarse,
                             presmoother = gs(pre, iter), postsmoother = gs(post, iter)) :
        ruge_stuben(A; strength = Classical(strength),
                    presmoother = gs(pre, iter), postsmoother = gs(post, iter))
    cycle = γ == 1 ? AlgebraicMultigrid.V() : AlgebraicMultigrid.W()
    sweeps = sweeps_of(pre, iter) + sweeps_of(post, iter)
    c = fixed_candidate(P -> aspreconditioner(build(P.A), cycle), amg_apply!)
    return (label, c, P -> amg_ops(build(P.A), sweeps, γ) / nnz(P.A))
end

function baselines()
    out = Any[
        ("Jacobi-PCG", fixed_candidate(P -> nothing, jacobi_apply!), P -> P.n / nnz(P.A)),
        ("SGS-PCG", fixed_candidate(P -> nothing, sgs_apply!), P -> 2.0),
        amg_config("AMG-PCG (smoothed aggregation)", :sa, 0.0),
        amg_config("AMG-PCG (Ruge-Stuben)", :rs, 0.25),
    ]
    get(ENV, "SWEEP", "1") == "0" && return out
    coarse = [amg_config("AMG SA ε=0.08 fwd/bwd GS, max_coarse=$mc", :sa, 0.08; pre = :fwd, post = :bwd, max_coarse = mc)
              for mc in (100, 300, 500, 700, 1000)]
    get(ENV, "SWEEP", "1") == "coarse" && return vcat(out, coarse)
    append!(out, coarse)
    for ε in (0.0, 0.08, 0.25)
        ε > 0 && push!(out, amg_config("AMG SA ε=$ε", :sa, ε))
        push!(out, amg_config("AMG SA ε=$ε fwd/bwd GS", :sa, ε; pre = :fwd, post = :bwd))
    end
    push!(out, amg_config("AMG SA ε=0.0 2× sym GS", :sa, 0.0; iter = 2))
    push!(out, amg_config("AMG SA ε=0.0 W-cycle", :sa, 0.0; γ = 2))
    push!(out, amg_config("AMG SA ε=0.08 W-cycle", :sa, 0.08; γ = 2))
    push!(out, amg_config("AMG RS θ=0.5", :rs, 0.5))
    push!(out, amg_config("AMG RS θ=0.25 fwd/bwd GS", :rs, 0.25; pre = :fwd, post = :bwd))
    push!(out, amg_config("AMG RS θ=0.5 fwd/bwd GS", :rs, 0.5; pre = :fwd, post = :bwd))
    push!(out, amg_config("AMG RS θ=0.25 2× sym GS", :rs, 0.25; iter = 2))
    push!(out, amg_config("AMG RS θ=0.25 W-cycle", :rs, 0.25; γ = 2))
    return out
end

# ---------------------------------------------------------------- run folders

"""(key, label, candidate, θ, code) for a run folder's best program and its tuned start."""
function run_programs(dir)
    rows = [JSON.parse(l; allownan = true) for l in eachline(joinpath(dir, "candidates.jsonl"))]
    test = JSON.parsefile(joinpath(dir, "test.json"); allownan = true)
    out = []
    for (key, it) in (("best", test["best"]["iteration"]), ("start", test["start"]["iteration"]))
        row = rows[findfirst(r -> r["iteration"] == it, rows)]
        c = load_candidate(row["code"], "precond")
        label = key == "best" ? basename(dir) : "tuned starting program ($(basename(dir)))"
        push!(out, (key, label, c, Float64.(test[key]["theta"]), row["code"]))
    end
    return out
end

function main(family, N, dirs)
    levels = contrast_levels(DATADIR, family, N)
    probs = load_problems(DATADIR, family, N, "test", 1:16, levels)
    ends = unique([first(probs), last(probs)])          # cost is averaged over these, as in the harness
    results = []
    function score!(label, kind, c, θ, opcost)
        t = @elapsed r = Base.invokelatest(evaluate_iterations, c, θ, probs, MAXIT)
        counted = opcost === nothing ? nothing : begin
            v = [Base.invokelatest(opcost, P) for P in ends]
            any(x -> x === nothing, v) ? nothing : mean(v)
        end
        fixed = r["prepare_cost"] + r["setup_cost"]
        cscore = counted === nothing ? nothing :
            mean(log10(fixed + e * (1 + counted)) for v in values(r["effective_iterations"]) for e in v)
        delete!(r, "effective_iterations")
        push!(results, merge(Dict("method" => label, "kind" => kind,
                                  "counted_cost" => counted, "counted_score" => cscore), r))
        @printf("%-44s score %.3f  counted %s  cost %5.1f (counted %s)  prepare+setup %7.1f  failed %3d  (%.0f s)\n",
                label, r["score"], cscore === nothing ? "  –  " : @sprintf("%.3f", cscore),
                r["cost_per_iteration"], counted === nothing ? "–" : @sprintf("%.1f", counted),
                fixed, r["failed"], t)
        flush(stdout)
    end
    for (label, c, opcost) in baselines()
        score!(label, "baseline", c, Float64[], opcost)
    end
    seen = Set{String}()
    for dir in dirs
        for (key, label, c, θ, code) in run_programs(dir)
            key == "start" && (code in seen) && continue    # each distinct tuned seed once
            key == "start" && push!(seen, code)
            println("  ", label, ": passes per level over (A, P) = ", pass_counts(code))
            score!(label, key == "best" ? "search" : "seed", c, θ, P -> seed_ops(c, code, P))
        end
    end
    mkpath(OUTDIR)
    name = "$(family)$(N)$(get(ENV, "TAG", ""))"
    write(joinpath(OUTDIR, "$name.json"), JSON.json(results, 2))
    write_table(joinpath(OUTDIR, "$name.md"), family, N, levels, results)
end

function write_table(path, family, N, levels, results)
    keys_ = [@sprintf("%g", lv) for lv in levels]
    lo, mid, hi = keys_[1], keys_[cld(length(keys_), 2)], keys_[end]
    open(path, "w") do io
        println(io, "# Test-split work, $family N = $N (16 instances × $(length(levels)) levels)\n")
        println(io, "Score = mean log10 work in matvec equivalents (lower is better), all on one machine. ",
                    "Cost per iteration timed against matvec!; counted score uses the counted cost ",
                    "(passes over nonzeros, in units of nnz(A); see score_baselines.jl), prepare + setup timed in both.\n")
        println(io, "| Method | Score (timed) | Score (counted) | Iterations only | Cost per iteration (timed / counted) | Prepare + setup | Median iterations ($lo / $mid / $hi) | Median work ($lo / $mid / $hi) | Unconverged |")
        println(io, "|---|---|---|---|---|---|---|---|---|")
        for r in sort(results; by = r -> r["score"])
            its, work = r["median_iterations_by_contrast"], r["median_work_by_contrast"]
            cc = r["counted_cost"] === nothing ? "–" : @sprintf("%.1f", r["counted_cost"])
            cs = r["counted_score"] === nothing ? "–" : @sprintf("%.3f", r["counted_score"])
            @printf(io, "| %s | %.3f | %s | %.3f | %.1f / %s | %.1f | %.0f / %.0f / %.0f | %.0f / %.0f / %.0f | %d |\n",
                    r["method"], r["score"], cs, r["iteration_score"], r["cost_per_iteration"], cc,
                    r["prepare_cost"] + r["setup_cost"], its[lo], its[mid], its[hi],
                    work[lo], work[mid], work[hi], r["failed"])
        end
    end
end

main(ARGS[1], parse(Int, ARGS[2]), ARGS[3:end])

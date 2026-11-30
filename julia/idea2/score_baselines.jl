# Scores standard preconditioners and finished search runs on the test split, in the same
# work units as the search (docs/idea2_runs.md, steps 4 and 14). Every method goes through
# the harness's own evaluate_iterations: flexible CG, ‖r‖/‖b‖ ≤ 1e-8, cap maxit (extrapolated
# past it), work = prepare + setup + iterations × (1 + cost), in matvec! equivalents timed on
# this machine. AMG's hierarchy is built in prepare, so its setup counts as fixed work.
#
# Baselines: Jacobi-PCG, symmetric Gauss–Seidel-PCG, and AMG-PCG (AlgebraicMultigrid.jl,
# smoothed aggregation and Ruge–Stüben, one V-cycle with symmetric Gauss–Seidel smoothing, the
# same defaults as pyamg). Runs: each run folder's best program with its tuned θ, and the
# tuned starting program of the first run, rescored here so all numbers come from one machine.
#
# AlgebraicMultigrid lives in its own environment (julia/idea2/baselines) so the main
# Manifest is unchanged; stack it on the load path:
#
#   JULIA_LOAD_PATH="@:$PWD/julia/idea2/baselines:@stdlib" julia --project=julia \
#       julia/idea2/score_baselines.jl channels 64 results/idea2/channels64-precond-*-r*
#
# Writes results/idea2/baselines-work/<family><N>.json and .md.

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

const BASELINES = [
    ("Jacobi-PCG", fixed_candidate(P -> nothing, jacobi_apply!)),
    ("SGS-PCG", fixed_candidate(P -> nothing, sgs_apply!)),
    ("AMG-PCG (smoothed aggregation)", fixed_candidate(P -> aspreconditioner(smoothed_aggregation(P.A)), amg_apply!)),
    ("AMG-PCG (Ruge-Stuben)", fixed_candidate(P -> aspreconditioner(ruge_stuben(P.A)), amg_apply!)),
]

"""(label, candidate, θ) for a run folder's best program, and its tuned starting program."""
function run_programs(dir)
    rows = [JSON.parse(l; allownan = true) for l in eachline(joinpath(dir, "candidates.jsonl"))]
    test = JSON.parsefile(joinpath(dir, "test.json"); allownan = true)
    out = []
    for (key, it) in (("best", test["best"]["iteration"]), ("start", test["start"]["iteration"]))
        row = rows[findfirst(r -> r["iteration"] == it, rows)]
        c = load_candidate(row["code"], "precond")
        push!(out, (key, c, Float64.(test[key]["theta"])))
    end
    return out
end

function main(family, N, dirs)
    levels = contrast_levels(DATADIR, family, N)
    probs = load_problems(DATADIR, family, N, "test", 1:16, levels)
    results = []
    function score!(label, kind, c, θ)
        t = @elapsed r = Base.invokelatest(evaluate_iterations, c, θ, probs, MAXIT)
        push!(results, merge(Dict("method" => label, "kind" => kind), r))
        @printf("%-40s score %.3f  iterations-only %.3f  cost %5.1f  prepare+setup %7.1f  failed %3d  (%.0f s)\n",
                label, r["score"], r["iteration_score"], r["cost_per_iteration"],
                r["prepare_cost"] + r["setup_cost"], r["failed"], t)
        flush(stdout)
    end
    for (label, c) in BASELINES
        score!(label, "baseline", c, Float64[])
    end
    for (k, dir) in enumerate(dirs)
        for (key, c, θ) in run_programs(dir)
            key == "start" && k > 1 && continue          # the tuned seed once is enough
            score!(key == "best" ? basename(dir) : "tuned starting program", key == "best" ? "search" : "seed", c, θ)
        end
    end
    mkpath(OUTDIR)
    name = "$(family)$(N)"
    write(joinpath(OUTDIR, "$name.json"), JSON.json(results, 2))
    write_table(joinpath(OUTDIR, "$name.md"), family, N, levels, results)
end

function write_table(path, family, N, levels, results)
    keys_ = [@sprintf("%g", lv) for lv in levels]
    lo, mid, hi = keys_[1], keys_[cld(length(keys_), 2)], keys_[end]
    open(path, "w") do io
        println(io, "# Test-split work, $family N = $N (16 instances × $(length(levels)) levels)\n")
        println(io, "Score = mean log10 work in matvec equivalents (lower is better), all timed on one machine.\n")
        println(io, "| Method | Score | Iterations only | Cost per iteration | Prepare + setup | Median iterations ($lo / $mid / $hi) | Median work ($lo / $mid / $hi) | Unconverged |")
        println(io, "|---|---|---|---|---|---|---|---|")
        for r in sort(results; by = r -> r["score"])
            its, work = r["median_iterations_by_contrast"], r["median_work_by_contrast"]
            @printf(io, "| %s | %.3f | %.3f | %.1f | %.1f | %.0f / %.0f / %.0f | %.0f / %.0f / %.0f | %d |\n",
                    r["method"], r["score"], r["iteration_score"], r["cost_per_iteration"],
                    r["prepare_cost"] + r["setup_cost"], its[lo], its[mid], its[hi],
                    work[lo], work[mid], work[hi], r["failed"])
        end
    end
end

main(ARGS[1], parse(Int, ARGS[2]), ARGS[3:end])

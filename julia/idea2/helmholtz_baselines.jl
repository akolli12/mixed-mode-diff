# Helmholtz baselines in work units (step 18), on the test split, every frequency, with the
# harness's own evaluate_iterations (restarted flexible GMRES, ‖r‖/‖b‖ ≤ 1e-8, work counted as
# for the search including GMRES orthogonalisation). No LLM, free. From the repo root:
#
#   OPENBLAS_NUM_THREADS=1 julia +1.11 --project=julia julia/idea2/helmholtz_baselines.jl inclusions [freqs] [run folders...]
#
# freqs: comma-separated (default: all in the data). Methods:
#   no preconditioner
#   direct solve: sparse LU of A itself, so GMRES takes one iteration (in 2D a sparse direct
#       solver is a strong competitor at these sizes; LLM programs may not use it)
#   exact shifted Laplacian (β = 0.5): sparse LU of A − 0.5i diag(k2) in prepare, the classic
#       reference (few iterations, but the LU's setup and solves grow fast with the grid)
#   textbook shifted-Laplacian multigrid: seeds/precond_helmholtz_slmg.jl at THETA0
#       (α = 1, β = 0.5, damped Jacobi), i.e. before any tuning
#   and, for each run folder given (search.py output), its best program with its tuned θ
#       (a `--seed-only` folder gives the Enzyme-tuned starting program).
# Writes results/idea2/baselines-work/helmholtz_<medium><TAG>.json and .md.

include("harness.jl")
using JSON

const DATADIR = joinpath(@__DIR__, "..", "..", "data", "diffusion")   # Helmholtz data is found next to it
const OUTDIR = joinpath(@__DIR__, "..", "..", "results", "idea2", "baselines-work")
const MAXIT = 1000                     # at 32 wavelengths even the exact shifted Laplacian needs > 500

function main(medium, freqs, dirs)
    family = "helmholtz_$medium"
    levels = freqs === nothing ? contrast_levels(DATADIR, family, 0) : freqs
    probs = load_problems(DATADIR, family, 0, "test", 1:8, levels)     # the test split has 8 instances
    println("$family test split: frequencies $levels, $(length(probs)) problems")
    load(file) = load_candidate(read(joinpath(@__DIR__, file), String), "precond")
    methods = Any[("no preconditioner", load("tests/precond_identity_helmholtz.jl"), nothing),
                  ("direct solve: sparse LU of A itself (1 iteration)", load("tests/precond_exact_helmholtz.jl"), nothing),
                  ("exact shifted Laplacian (β = 0.5, sparse LU)", load("tests/precond_exact_shifted_helmholtz.jl"), nothing),
                  ("shifted-Laplacian multigrid, textbook θ (seed at THETA0)", load("seeds/precond_helmholtz_slmg.jl"), nothing)]
    for dir in dirs
        rows = [JSON.parse(l; allownan = true) for l in eachline(joinpath(dir, "candidates.jsonl"))]
        test = JSON.parsefile(joinpath(dir, "test.json"); allownan = true)
        it = test["best"]["iteration"]
        row = rows[findfirst(r -> r["iteration"] == it, rows)]
        push!(methods, (basename(dir), load_candidate(row["code"], "precond"), Float64.(test["best"]["theta"])))
    end
    results = []
    for (label, c, θ) in methods
        θ = θ === nothing ? c.theta0 : θ
        t = @elapsed r = Base.invokelatest(evaluate_iterations, c, θ, probs, MAXIT)
        delete!(r, "effective_iterations")
        push!(results, merge(Dict("method" => label, "theta" => θ), r))
        @printf("%-58s score %.3f  cost %5.1f  prepare+setup (largest) %8.1f  failed %3d  (%.0f s)\n",
                label, r["score"], r["cost_per_iteration"], r["prepare_cost"] + r["setup_cost"], r["failed"], t)
        ks = sort(collect(keys(r["median_iterations_by_contrast"])); by = x -> parse(Float64, x))
        println("    iterations ", join(["$k: $(round(Int, r["median_iterations_by_contrast"][k]))" for k in ks], ", "),
                " | work ", join(["$k: $(round(Int, r["median_work_by_contrast"][k]))" for k in ks], ", "))
        flush(stdout)
    end
    mkpath(OUTDIR)
    name = "helmholtz_$(medium)$(get(ENV, "TAG", ""))"
    write(joinpath(OUTDIR, "$name.json"), JSON.json(results, 2))
    ks = sort(collect(keys(first(results)["median_iterations_by_contrast"])); by = x -> parse(Float64, x))
    open(joinpath(OUTDIR, "$name.md"), "w") do io
        println(io, "# Helmholtz $medium, test split (8 instances per frequency)\n")
        println(io, "Score = mean log10 work in matvec equivalents (lower is better), restarted flexible GMRES($(GMRES_RESTART)) ",
                    "to 1e-8, work = prepare + setup + iterations × (1 + cost) + orthogonalisation; all on one machine.\n")
        println(io, "| Method | Score | Cost per iteration | Prepare + setup (largest grid) | Median iterations (", join(ks, " / "),
                    ") | Median work (", join(ks, " / "), ") | Unconverged |")
        println(io, "|---|---|---|---|---|---|---|")
        for r in sort(results; by = r -> r["score"])
            @printf(io, "| %s | %.3f | %.1f | %.0f | %s | %s | %d |\n", r["method"], r["score"], r["cost_per_iteration"],
                    r["prepare_cost"] + r["setup_cost"],
                    join([string(round(Int, r["median_iterations_by_contrast"][k])) for k in ks], " / "),
                    join([string(round(Int, r["median_work_by_contrast"][k])) for k in ks], " / "), r["failed"])
        end
    end
    println("Wrote ", joinpath(OUTDIR, "$name.md"))
end

freqs = length(ARGS) >= 2 && occursin(r"^[0-9.,]+$", ARGS[2]) ? parse.(Float64, split(ARGS[2], ",")) : nothing
dirs = ARGS[(freqs === nothing ? 2 : 3):end]
main(ARGS[1], freqs, dirs)

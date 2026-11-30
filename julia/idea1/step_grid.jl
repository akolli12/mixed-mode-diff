# Step-length analysis for Part A (step A1 in docs/idea2_runs.md). No LLM calls; free.
#
#   julia --project=julia julia/idea1/step_grid.jl
#
# For every scored LLM proposal saved in results/idea1/*/steps.jsonl (θ → θ_new, direction
# d = θ_new − θ), evaluates the loss along the proposal's own line, f(θ + α d), on a fixed
# grid of step multipliers α (0 = stay, 1 = the LLM's own step). python/idea1/stepsize.py
# then compares step-length corrections (constant rescaling, accept/reject, backtracking,
# short line searches, a learned calibrator) on these values at equal numbers of loss
# evaluations, without asking the LLM again.
#
# Writes results/idea1/stepsize/grid.jsonl, one row per proposal:
#   folder, run_id, step, sample, alphas, losses (null where the program fails or blows up)

using JSON

include("load_program.jl")

const ALPHAS = [0.0; 2.0 .^ (-6:3)]          # 0, 1/64, ..., 1/2, 1, 2, 4, 8
const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const OUT = joinpath(REPO, "results", "idea1", "stepsize", "grid.jsonl")

safe(f, θ) = (v = try Base.invokelatest(f, θ) catch; NaN end; isfinite(v) ? Float64(v) : nothing)
tovec(x) = x isa AbstractString ? Float64.(JSON.parse(x)) : Float64.(x)

function main()
    files = filter(isfile, [joinpath(REPO, "results", "idea1", d, "steps.jsonl")
                            for d in readdir(joinpath(REPO, "results", "idea1"))])
    programs = Dict{String,Any}()
    n = 0
    open(OUT, "w") do io
        for file in files
            folder = basename(dirname(file))
            for line in eachline(file)
                r = JSON.parse(line)
                tn = get(r, "theta_new", nothing)
                (tn === nothing || tn == "None") && continue
                path = joinpath(REPO, r["program"])
                isfile(path) || continue
                prog = get!(() -> load_program(path), programs, path)
                θ, θnew = tovec(r["theta"]), tovec(tn)
                length(θ) == length(θnew) || continue
                d = θnew .- θ
                losses = [safe(prog.f, θ .+ α .* d) for α in ALPHAS]
                println(io, JSON.json(Dict("folder" => folder, "run_id" => r["run_id"], "step" => r["step"],
                                           "sample" => get(r, "sample", 0), "alphas" => ALPHAS, "losses" => losses)))
                n += 1
                n % 500 == 0 && println("  $n proposals")
            end
        end
    end
    println("Wrote $n proposals from $(length(programs)) programs to $OUT")
end

main()

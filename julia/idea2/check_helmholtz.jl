# Checks the Helmholtz part of the Idea 2 harness (step 18; no LLM, free). Run from the repo
# root with the Manifest's Julia:
#
#   julia +1.11 --project=julia julia/idea2/check_helmholtz.jl [medium] [freqs]
#
# e.g. `... check_helmholtz.jl inclusions 2,4,8,16` (the defaults). In order:
#   1. problems: sizes, matvec! vs A*x, A complex symmetric, the k2 shift vs MMDData's own
#      shifted-Laplacian matrix
#   2. GMRES: with the exact inverse of A it must take 1 iteration; with no preconditioner and
#      with the exact shifted Laplacian (β = 0.5), iterations by frequency (they should grow)
#   3. the starting program seeds/precond_helmholtz_slmg.jl: cost per iteration, Enzyme vs
#      finite differences on every θ, a short tuning, iterations and work by frequency before
#      and after, and the gradient report

include("harness.jl")

medium = length(ARGS) >= 1 ? ARGS[1] : "inclusions"
freqs = length(ARGS) >= 2 ? parse.(Float64, split(ARGS[2], ",")) : [2.0, 4.0, 8.0, 16.0]
family = "helmholtz_$medium"
datadir = joinpath(@__DIR__, "..", "..", "data", "diffusion")   # Helmholtz data is found next to it
println("$family: frequencies available ", contrast_levels(datadir, family, 0), "; using ", freqs)
train = load_problems(datadir, family, 0, "train", 1:2, freqs)
val = load_problems(datadir, family, 0, "train", 5:6, freqs)
m, maxit = 20, 500
load(file) = load_candidate(read(joinpath(@__DIR__, file), String), "precond")
show_its(r) = join([@sprintf("%s: %.0f", k, r["median_iterations_by_contrast"][k])
                    for k in sort(collect(keys(r["median_iterations_by_contrast"])); by = x -> parse(Float64, x))], ", ")
show_work(r) = join([@sprintf("%s: %.0f", k, r["median_work_by_contrast"][k])
                     for k in sort(collect(keys(r["median_work_by_contrast"])); by = x -> parse(Float64, x))], ", ")

println("\n=== 1. problems")
for P in unique(P -> P.freq, train)
    x = randn(ComplexF64, P.n); y = zeros(ComplexF64, P.n)
    matvec!(y, P, x)
    hs = load_helmholtz(joinpath(helmholtz_dir(datadir), "helmholtz_$(medium)_train.h5"))
    Ash, _, _ = helmholtz_instance(hs, Int(P.freq), 1; beta = 0.5)
    shift_err = norm(Ash - (P.A - 0.5im * spdiagm(0 => P.k2))) / norm(Ash)
    @printf("freq %4.0f: N = %3d, nt = %3d, n = %6d, nnz/n = %.2f | matvec! err %.1e | ‖A - Aᵀ‖ %.1e | shift err %.1e\n",
            P.freq, P.N, P.nt, P.n, nnz(P.A) / P.n, norm(y - P.A * x) / norm(P.A * x),
            norm(P.A - transpose(P.A)), shift_err)
end

println("\n=== 2. GMRES (restart $(GMRES_RESTART), tolerance $(TOL))")
for (name, file) in [("exact inverse of A (must be 1)", "tests/precond_exact_helmholtz.jl"),
                     ("no preconditioner", "tests/precond_identity_helmholtz.jl"),
                     ("exact shifted Laplacian, β = 0.5", "tests/precond_exact_shifted_helmholtz.jl")]
    c = load(file)
    r = Base.invokelatest(evaluate_iterations, c, c.theta0, val, maxit)
    @printf("%-34s iterations %s\n%-34s work       %s  (cost/iteration %.1f, prepare+setup at the largest %.0f)\n",
            name, show_its(r), "", show_work(r), 1 + r["cost_per_iteration"], r["prepare_cost"] + r["setup_cost"])
end

println("\n=== 3. starting program seeds/precond_helmholtz_slmg.jl (m = $m)")
c = load("seeds/precond_helmholtz_slmg.jl")
for P in unique(P -> P.freq, train)
    C = prepared(c, P)
    @printf("freq %4.0f: %d levels, grid sides %s, prepare %.2f s\n", P.freq, length(C.mats),
            [round(Int, sqrt(length(M.dpos))) for M in C.mats], c.prep_time[P])
end
cost = Base.invokelatest(cost_per_iteration, c, c.theta0, val[end]; limit = MAX_COST)
@printf("cost of one precond! call at the largest frequency: %.1f matvecs (limit %.0f)\n", cost, MAX_COST)
t0 = time()
losses, g = Base.invokelatest(loss_and_grad, c, c.theta0, train, m)
@printf("training loss %.3f (log10 |r|/|b| after %d GMRES steps); gradient %.1f s incl. compile\n", mean(losses), m, time() - t0)
for i in eachindex(c.theta0)
    h = 1e-5 * (c.upper[i] - c.lower[i])
    θp = copy(c.theta0); θp[i] += h; θm = copy(c.theta0); θm[i] -= h
    fd = (Base.invokelatest(mean_loss, c, θp, train, m) - Base.invokelatest(mean_loss, c, θm, train, m)) / 2h
    @printf("  %-26s enzyme %+.6e   finite diff %+.6e   rel diff %.1e\n", c.names[i], g[i], fd,
            abs(g[i] - fd) / max(abs(fd), 1e-12))
end
before = Base.invokelatest(evaluate_iterations, c, c.theta0, val, maxit)
t0 = time()
best, hist, g0 = Base.invokelatest(tune, c, train, m; steps = 15)
@printf("tuning 15 steps (%.0f s): loss %.3f -> %.3f\n  θ %s\n -> %s\n", time() - t0, hist[1], best.L,
        c.theta0, round.(best.θ; digits = 3))
after = Base.invokelatest(evaluate_iterations, c, best.θ, val, maxit)
@printf("score (mean log10 work): %.3f -> %.3f; cost per iteration %.1f matvecs\n", before["score"], after["score"],
        1 + after["cost_per_iteration"])
println("  iterations before: ", show_its(before), "\n  iterations after:  ", show_its(after))
println("  work before:       ", show_work(before), "\n  work after:        ", show_work(after))
rep = Base.invokelatest(gradient_report, c, best, hist, g0, train, m)
println("  gradient check: ", rep["gradient_check"])
println("  params: ", [(p["name"], round(p["value"]; digits = 3), p["at_bound"], round(p["relative_sensitivity"]; digits = 2))
                       for p in rep["params"]])
println("  training loss by frequency: ", rep["train_loss_by_contrast"])

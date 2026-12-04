# Per-instance diagnosis for the Helmholtz harness (step 18): why did one instance at 16
# wavelengths fail for every method in check_helmholtz.jl? From the repo root:
#
#   julia +1.11 --project=julia julia/idea2/diagnose_helmholtz.jl inclusions 8,16
#
# For each frequency and training instance 1-8: finite data, ‖b‖, the sparse-LU solve's
# residual, GMRES iterations with the exact inverse and with no preconditioner (and the last
# residual / breakdown), the seed's training loss (m = 20) at THETA0, and the seed's V-cycle
# used as a stand-alone solver for its own shifted Laplacian (convergence factor per cycle;
# < 1 means the V-cycle converges, ≥ 1 that it diverges).

include("harness.jl")

medium = length(ARGS) >= 1 ? ARGS[1] : "inclusions"
freqs = length(ARGS) >= 2 ? parse.(Float64, split(ARGS[2], ",")) : [8.0, 16.0]
family = "helmholtz_$medium"
datadir = joinpath(@__DIR__, "..", "..", "data", "diffusion")
load(file) = load_candidate(read(joinpath(@__DIR__, file), String), "precond")
exact = load("tests/precond_exact_helmholtz.jl")
ident = load("tests/precond_identity_helmholtz.jl")
seed = load("seeds/precond_helmholtz_slmg.jl")

for f in freqs, s in 1:8
    P = only(load_problems(datadir, family, 0, "train", [s], [f]))
    finite = all(isfinite, P.A.nzval) && all(isfinite, P.b) && all(isfinite, P.k2)
    F = prepared(exact, P)
    xs = F \ P.b
    lu_res = cnorm(P.b - P.A * xs) / cnorm(P.b)
    its_e, res_e = Base.invokelatest(iterations_precond, exact.f1, exact.f2, P, prepared(exact, P), exact.theta0, 50)
    its_i, res_i = Base.invokelatest(iterations_precond, ident.f1, ident.f2, P, prepared(ident, P), ident.theta0, 500)
    θ = seed.theta0
    loss = Base.invokelatest(problem_loss, run_precond, seed.f1, seed.f2, P, prepared(seed, P), θ, 20)
    # V-cycle as a solver for M = A + ((1 - α) - iβ) diag(k2)
    M = P.A + ((1 - θ[1]) - im * θ[2]) * spdiagm(0 => P.k2)
    S = Base.invokelatest(seed.f1, P, prepared(seed, P), θ)
    x = zeros(ComplexF64, P.n); z = similar(x); r = copy(P.b); r0 = cnorm(r)
    for _ in 1:10
        Base.invokelatest(seed.f2, z, r, P, S, θ)
        x .+= z; r .= P.b .- M * x
    end
    ρ = (cnorm(r) / r0)^(1 / 10)
    @printf("freq %3.0f inst %d: finite %s | ‖b‖ %.2e | LU residual %.1e | GMRES exact inverse: %d its (res %.1e) | no precond: %s its (res %.1e) | seed loss(m=20) %7.3f | V-cycle factor %.3f\n",
            f, s, finite, cnorm(P.b), lu_res, its_e, res_e, its_i > 500 ? ">500" : string(its_i), res_i, loss, ρ)
    flush(stdout)
end

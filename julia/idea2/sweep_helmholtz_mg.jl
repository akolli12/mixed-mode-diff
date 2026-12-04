# Settings for the Helmholtz seed (step 18; no LLM, free): multigrid with alternating line
# Gauss–Seidel on the shifted Laplacian with the real PML (seeds/precond_helmholtz_slmg.jl).
#
#   julia +1.11 --project=julia julia/idea2/sweep_helmholtz_mg.jl inclusions 2,8,16
#
# On training instance 2 at each frequency, for each shift β: GMRES iterations with the exact
# shifted Laplacian (sparse LU; the best this M can do), then for each smoother and coarsest
# grid size:
#   V-cycle factor    the V-cycle as a stand-alone solver for M (< 1 converges; ~0.1-0.3 is
#                     textbook multigrid on the plain Laplacian)
#   GMRES             iterations with one V-cycle as the preconditioner (what the seed does)
#   cost              matvecs per V-cycle (timed, as the harness counts it)

include("harness.jl")

medium = length(ARGS) >= 1 ? ARGS[1] : "inclusions"
freqs = length(ARGS) >= 2 ? parse.(Float64, split(ARGS[2], ",")) : [2.0, 8.0, 16.0]
family = "helmholtz_$medium"
datadir = joinpath(@__DIR__, "..", "..", "data", "diffusion")
src = read(joinpath(@__DIR__, "seeds", "precond_helmholtz_slmg.jl"), String)
const MAXIT = 500
its_str(its) = its > MAXIT ? ">$MAXIT" : lpad(its, 4)

for f in freqs
    P = only(load_problems(datadir, family, 0, "train", [2], [f]))
    println("\nfreq $f (n = $(P.n))")
    for β in (0.8, 1.0)
        M = P.A + (-im * β) * spdiagm(0 => P.k2)
        F = lu(M)
        its_M, _ = iterations_precond((P, C, θ) -> F, (z, r, P, S, θ) -> ldiv!(z, S, r), P, nothing, Float64[], MAXIT)
        println("  β = $β: exact shifted Laplacian needs $its_M GMRES iterations")
        println("     smoother       coarsest | V-cycle factor | GMRES  | cost | seconds")
        for (sm, ω) in ((:line, 0.8), (:line, 0.6)), side in (10, 25)
            code = replace(src, "const SMOOTHER = :line" => "const SMOOTHER = :$sm",
                                "const MAX_COARSEST_SIDE = 10" => "const MAX_COARSEST_SIDE = $side")
            c = load_candidate(code, "precond")
            θ = [1.0, β, ω, ω, 1.0]
            t = @elapsed begin
                S = Base.invokelatest(c.f1, P, prepared(c, P), θ)
                x = zeros(ComplexF64, P.n); z = similar(x); r = copy(P.b); r0 = cnorm(r)
                for _ in 1:10
                    Base.invokelatest(c.f2, z, r, P, S, θ)
                    x .+= z; r .= P.b .- M * x
                end
                ρ = (cnorm(r) / r0)^(1 / 10)
                its, _ = Base.invokelatest(iterations_precond, c.f1, c.f2, P, prepared(c, P), θ, MAXIT)
                cost = Base.invokelatest(cost_per_iteration, c, θ, P)
            end
            @printf("     %-6s ω=%.1f    %3d   |   %9.3f    | %s  | %4.1f | %.1f\n", sm, ω, side, ρ, its_str(its), cost, t)
            flush(stdout)
        end
    end
end

# Why is the seed's multigrid weak? (step 18; no LLM, free)
#
#   julia +1.11 --project=julia julia/idea2/diagnose_helmholtz_mg.jl inclusions 2,4
#
# The seed's V-cycle, as a stand-alone solver (factor per cycle; < 1 converges, ~0.1-0.3 is
# what multigrid normally achieves), on four operators of increasing difficulty, on one
# training instance per frequency:
#   Laplacian, no PML       the plain 5-point Laplacian on the same grid (a sanity check:
#                           if this is poor, the multigrid code has a bug)
#   stretched Laplacian     the PML-stretched Laplacian L (α = β = 0): tests the PML alone
#   shifted, β = 0.5 / 1.0  the shifted Laplacians the seed is meant for
# for two-grid (exact coarse solve on the first coarse grid) and the full V-cycle, with damped
# Jacobi (ω = 0.6, 0.8) and SOR (ω = 1.0, 1.2), one sweep before and after.

include("harness.jl")

medium = length(ARGS) >= 1 ? ARGS[1] : "inclusions"
freqs = length(ARGS) >= 2 ? parse.(Float64, split(ARGS[2], ",")) : [2.0, 4.0]   # two-grid uses a dense coarse LU: keep the grids small
family = "helmholtz_$medium"
datadir = joinpath(@__DIR__, "..", "..", "data", "diffusion")
src = read(joinpath(@__DIR__, "seeds", "precond_helmholtz_slmg.jl"), String)

"""The same problem with A replaced by the plain 5-point Dirichlet Laplacian and no k² term."""
function laplacian_problem(P)
    nt, h = P.nt, P.h
    I = Int[]; J = Int[]; V = ComplexF64[]
    id(i, j) = i + nt * (j - 1)
    for j in 1:nt, i in 1:nt
        push!(I, id(i, j)); push!(J, id(i, j)); push!(V, 4 / h^2)
        for (a, b) in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            1 <= a <= nt && 1 <= b <= nt && (push!(I, id(i, j)); push!(J, id(a, b)); push!(V, -1 / h^2))
        end
    end
    A = sparse(I, J, V, nt^2, nt^2)
    return HelmholtzProblem(P.medium, P.freq, P.omega, P.N, P.npml, nt, P.n, h, P.c, A, Vector(diag(A)),
                            zeros(ComplexF64, P.n), P.b)
end

function vfactor(c, P, θ)
    M = P.A + ((1 - θ[1]) - im * θ[2]) * spdiagm(0 => P.k2)
    S = Base.invokelatest(c.f1, P, prepared(c, P), θ)
    x = zeros(ComplexF64, P.n); z = similar(x); r = copy(P.b); r0 = cnorm(r)
    for _ in 1:10
        Base.invokelatest(c.f2, z, r, P, S, θ)
        x .+= z; r .= P.b .- M * x
    end
    return (cnorm(r) / r0)^(1 / 10)
end

for f in freqs
    P = only(load_problems(datadir, family, 0, "train", [2], [f]))
    Plap = laplacian_problem(P)
    twogrid_side = P.nt ÷ 2                       # coarsening stops after one level
    println("\nfreq $f (nt = $(P.nt), PML $(P.npml) nodes per side): V-cycle factor per cycle")
    println("  operator               smoother      | two-grid | full V-cycle")
    for (name, Q, α, β) in (("Laplacian, no PML", Plap, 1.0, 0.0), ("stretched Laplacian", P, 0.0, 0.0),
                            ("shifted, β = 0.5", P, 1.0, 0.5), ("shifted, β = 1.0", P, 1.0, 1.0))
        for (sm, ω) in ((:jacobi, 0.6), (:jacobi, 0.8), (:sor, 1.0), (:sor, 1.2))
            out = Float64[]
            for side in (twogrid_side, 10)
                code = replace(src, "const MAX_COARSEST_SIDE = 10" => "const MAX_COARSEST_SIDE = $side",
                                    "const SMOOTHER = :jacobi" => "const SMOOTHER = :$sm")
                c = load_candidate(code, "precond")
                push!(out, vfactor(c, Q, [α, β, ω, ω, 1.0]))
            end
            @printf("  %-22s %-6s ω=%.1f  |  %6.3f  |  %6.3f\n", name, sm, ω, out[1], out[2])
            flush(stdout)
        end
    end
end

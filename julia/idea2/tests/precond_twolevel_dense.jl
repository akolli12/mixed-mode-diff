# Test program for the work-based score (not a seed): a two-level preconditioner with a
# DENSE n x n_c prolongation (2 x 2-cell aggregates, so n_c = n/4). Few iterations, but every
# application does two dense n x n_c products and a dense n_c x n_c triangular solve, which
# is the pattern the Phase 1a programs used to win on iteration count alone. check_harness.jl
# expects its cost per iteration to be above MAX_COST, so the server would reject it.

const THETA0 = [0.7, 1.0]
const LOWER = [0.0, 0.0]
const UPPER = [2.0, 2.0]
const THETA_NAMES = ["smoother_weight", "coarse_weight"]

const B = 2                                  # aggregate side, in cells

function prepare(P)
    N = P.N; Nc = N ÷ B; nc = Nc * Nc
    Pd = zeros(P.n, nc)                      # dense piecewise-constant prolongation
    for j in 1:N, i in 1:N
        Pd[i + N * (j - 1), cld(i, B) + Nc * (cld(j, B) - 1)] = 1.0
    end
    AP = zeros(P.n, nc); col = zeros(P.n)
    for q in 1:nc
        matvec!(col, P, view(Pd, :, q)); AP[:, q] .= col
    end
    F = cholesky(Symmetric(Pd' * AP))
    return (Pd = Pd, F = F)
end

setup(P, C, θ) = (C = C, dinv = 1.0 ./ P.diag, rc = zeros(size(C.Pd, 2)), zc = zeros(size(C.Pd, 2)), t = zeros(P.n))

function precond!(z, r, P, S, θ)
    mul!(S.rc, transpose(S.C.Pd), r)
    ldiv!(S.zc, S.C.F, S.rc)
    mul!(S.t, S.C.Pd, S.zc)
    for i in eachindex(z)
        z[i] = θ[1] * S.dinv[i] * r[i] + θ[2] * S.t[i]
    end
    return nothing
end

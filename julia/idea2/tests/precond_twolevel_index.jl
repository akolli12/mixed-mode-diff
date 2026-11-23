# Test program for the work-based score (not a seed): the same additive two-level
# preconditioner as precond_twolevel_dense.jl, but with 4 x 4-cell aggregates (n_c = n/16)
# and the prolongation stored as an aggregate index per cell, applied with loops. Its cost
# per iteration should be a few matvecs, well under MAX_COST.

const THETA0 = [0.7, 1.0]
const LOWER = [0.0, 0.0]
const UPPER = [2.0, 2.0]
const THETA_NAMES = ["smoother_weight", "coarse_weight"]

const B = 4                                  # aggregate side, in cells

function prepare(P)
    N = P.N; Nc = N ÷ B; nc = Nc * Nc
    agg = [cld(i, B) + Nc * (cld(j, B) - 1) for j in 1:N for i in 1:N]   # aggregate of each unknown
    Ac = zeros(nc, nc)                       # Ac = Pᵀ A P, summed entry by entry from the sparse A
    rows, vals = P.A.rowval, P.A.nzval
    for col in 1:P.n, q in P.A.colptr[col]:(P.A.colptr[col + 1] - 1)
        Ac[agg[rows[q]], agg[col]] += vals[q]
    end
    return (agg = agg, F = cholesky(Symmetric(Ac)), nc = nc)
end

setup(P, C, θ) = (C = C, dinv = 1.0 ./ P.diag, rc = zeros(C.nc), zc = zeros(C.nc))

function precond!(z, r, P, S, θ)
    fill!(S.rc, 0.0)
    for i in eachindex(r)
        S.rc[S.C.agg[i]] += r[i]
    end
    ldiv!(S.zc, S.C.F, S.rc)
    for i in eachindex(z)
        z[i] = θ[1] * S.dinv[i] * r[i] + θ[2] * S.zc[S.C.agg[i]]
    end
    return nothing
end

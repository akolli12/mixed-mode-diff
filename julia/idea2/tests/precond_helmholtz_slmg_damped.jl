# Test/reference copy (2026-12-02): Helmholtz seed variant with the PML replaced by a damping
# layer in the preconditioner. Its multigrid converges at 2 wavelengths, but as a preconditioner
# it needs ~10x more GMRES iterations than the shifted Laplacian with the real PML, even when
# solved exactly (sweep_helmholtz_mg.jl, results/idea2/sweep-helmholtz-mg2.log). Kept for comparison.
#
# Starting program for Helmholtz (frame "precond"): a shifted-Laplacian preconditioner
# (Erlangga, Vuik & Oosterlee 2004), approximately inverted by one geometric multigrid V-cycle,
# with the PML replaced by a damping layer.
#
# M = L0 - (α + iβ) K - iγ D, where L0 is the plain 5-point Laplacian on the whole grid
# (PML included, no stretching), K = diag(k²) with k = ω/c, and D = diag(k² w) with
# w = (depth into the PML / PML width)², 0 in the physical square. In the physical square
# M is A with k² replaced by (α + iβ) k² (α = 1, β = 0.5 is the textbook shift); in the PML
# the stretching of A is replaced by the damping term iγ k² w. Why: the stretched operator
# is strongly anisotropic in the PML, and multigrid with point smoothers does not converge on
# it (julia/idea2/diagnose_helmholtz_mg.jl, 2026-12-02; tests/precond_helmholtz_slmg_stretched.jl
# is that version), while on L0 it converges like textbook multigrid.
#
# prepare(P) (no θ, not differentiated) builds the hierarchy on the nt x nt node grid: the
# coarse nodes are every other node in each direction, interpolation is bilinear (zero
# beyond the outer boundary), and the coarse operators are Galerkin products, computed for
# L0, K and D separately on one sparsity pattern, so setup only combines them with θ.
# Coarsening stops at MAX_COARSEST_SIDE nodes per side.
#
# precond! applies one V-cycle from z = 0: NSWEEPS smoothing sweeps before and after the
# coarse correction on every level, and an exact solve on the coarsest level (at most
# MAX_COARSEST_SIDE^2 unknowns). Its matrix depends on θ, so setup factorises it with
# Gaussian elimination written as loops (partial pivoting), which Enzyme differentiates;
# a library factorisation (lu, \\) could not be differentiated.
# θ = (α, β, damping γ, smoother weight on the finest level, on the other levels,
#      coarse-correction weight).

const THETA0 = [1.0, 0.5, 2.0, 0.8, 0.8, 1.0]
const LOWER = [-1.0, 0.0, 0.0, 0.1, 0.1, 0.3]
const UPPER = [1.0, 1.5, 10.0, 1.2, 1.2, 2.0]
const THETA_NAMES = ["shift_real_alpha", "shift_imag_beta", "pml_damping_gamma", "fine_smoother_weight",
                     "coarse_smoother_weight", "coarse_correction_weight"]

const MAX_COARSEST_SIDE = 10
const MAX_LEVELS = 10
const NSWEEPS = 1                                 # smoothing sweeps before and after the coarse correction
const SMOOTHER = :jacobi                          # :jacobi (damped) or :sor (forward before, backward after)

const Mat = NamedTuple{(:ptr, :idx, :v0, :vk, :vd, :dpos),
                       Tuple{Vector{Int},Vector{Int},Vector{ComplexF64},Vector{ComplexF64},Vector{ComplexF64},Vector{Int}}}
const Prol = NamedTuple{(:pp, :pi, :pv), Tuple{Vector{Int},Vector{Int},Vector{Float64}}}

# ---------------------------------------------------------------- hierarchy (prepare only)

"""Position of each row's diagonal entry."""
function diag_positions(ptr, idx)
    n = length(ptr) - 1
    d = zeros(Int, n)
    for i in 1:n, q in ptr[i]:(ptr[i+1]-1)
        idx[q] == i && (d[i] = q)
    end
    return d
end

"""1D bilinear interpolation from ntc coarse nodes (fine node 2I) to nt fine nodes:
(coarse index, weight) pairs per fine node."""
function interp1d(nt, ntc)
    out = [Tuple{Int,Float64}[] for _ in 1:nt]
    for i in 1:nt
        if iseven(i)
            push!(out[i], (i ÷ 2, 1.0))
        else
            i - 1 >= 2 && push!(out[i], ((i - 1) ÷ 2, 0.5))
            i + 1 <= 2ntc && push!(out[i], ((i + 1) ÷ 2, 0.5))
        end
    end
    return out
end

"""2D interpolation as one row per fine node (tensor product of the 1D one)."""
function interpolation(nt, ntc)
    w1 = interp1d(nt, ntc)
    pp = ones(Int, nt * nt + 1); pi = Int[]; pv = Float64[]
    for j in 1:nt, i in 1:nt
        row = i + nt * (j - 1)
        for (I, a) in w1[i], (J, b) in w1[j]
            push!(pi, I + ntc * (J - 1)); push!(pv, a * b)
        end
        pp[row+1] = length(pi) + 1
    end
    return (pp = pp, pi = pi, pv = pv)
end

"""Row-stored product of two sparse matrices, for two value arrays at once on one pattern:
C1 = A(a1) B(b1) and C2 = A(a2) B(b2); B has ncols columns."""
function spgemm2(aptr, aidx, a1, a2, bptr, bidx, b1, b2, ncols)
    n = length(aptr) - 1
    pos = zeros(Int, ncols)
    cptr = ones(Int, n + 1); cidx = Int[]; c1 = ComplexF64[]; c2 = ComplexF64[]
    for i in 1:n
        start = length(cidx)
        for q in aptr[i]:(aptr[i+1]-1)
            k = aidx[q]
            for r in bptr[k]:(bptr[k+1]-1)
                col = bidx[r]
                if pos[col] > start
                    c1[pos[col]] += a1[q] * b1[r]
                    c2[pos[col]] += a2[q] * b2[r]
                else
                    push!(cidx, col); push!(c1, a1[q] * b1[r]); push!(c2, a2[q] * b2[r])
                    pos[col] = length(cidx)
                end
            end
        end
        cptr[i+1] = length(cidx) + 1
    end
    return cptr, cidx, c1, c2
end

"""Transpose of a row-stored real matrix with ncols columns."""
function transpose_rows(ptr, idx, val, ncols)
    cnt = zeros(Int, ncols + 1)
    for c in idx
        cnt[c+1] += 1
    end
    tptr = cumsum(cnt) .+ 1
    next = tptr[1:ncols]
    tidx = zeros(Int, length(idx)); tval = zeros(length(idx))
    for i in 1:(length(ptr) - 1), q in ptr[i]:(ptr[i+1]-1)
        c = idx[q]; tidx[next[c]] = i; tval[next[c]] = val[q]; next[c] += 1
    end
    return tptr, tidx, tval
end

"""Finest level: L0, diag(k²) and diag(k² w) on L0's 5-point pattern (row by row)."""
function finest_level(P)
    nt, h = P.nt, P.h
    Lp = P.npml * h
    x = [(i - P.npml - 0.5) * h for i in 1:nt]                 # node coordinates (as in the data)
    depth(t) = max(0.0, -t, t - 1.0) / Lp                      # depth into the PML, 0 to 1
    ptr = ones(Int, nt * nt + 1); idx = Int[]; v0 = ComplexF64[]; vk = ComplexF64[]; vd = ComplexF64[]
    for j in 1:nt, i in 1:nt
        row = i + nt * (j - 1)
        k2 = (P.omega / P.c[i, j])^2
        w = depth(x[i])^2 + depth(x[j])^2
        for (a, b) in ((i, j - 1), (i - 1, j), (i, j), (i + 1, j), (i, j + 1))
            (1 <= a <= nt && 1 <= b <= nt) || continue
            push!(idx, a + nt * (b - 1))
            diagonal = a == i && b == j
            push!(v0, diagonal ? 4 / h^2 : -1 / h^2)
            push!(vk, diagonal ? k2 : 0.0)
            push!(vd, diagonal ? k2 * w : 0.0)
        end
        ptr[row+1] = length(idx) + 1
    end
    return (ptr = ptr, idx = idx, v0 = v0, vk = vk, vd = vd, dpos = diag_positions(ptr, idx))
end

function prepare(P)
    nt = P.nt
    mats = Mat[finest_level(P)]
    prols = Prol[]
    while nt > MAX_COARSEST_SIDE && nt ÷ 2 >= 3 && length(mats) < MAX_LEVELS
        ntc = nt ÷ 2
        pr = interpolation(nt, ntc)
        M = mats[end]
        rptr, ridx, rval = transpose_rows(pr.pp, pr.pi, pr.pv, ntc^2)
        # Galerkin Pᵀ X P for X = L0, K, D (two passes of the paired product; same pattern)
        aptr, aidx, ap0, apk = spgemm2(M.ptr, M.idx, M.v0, M.vk, pr.pp, pr.pi, pr.pv, pr.pv, ntc^2)
        _, _, _, apd = spgemm2(M.ptr, M.idx, M.v0, M.vd, pr.pp, pr.pi, pr.pv, pr.pv, ntc^2)
        cptr, cidx, c0, ck = spgemm2(rptr, ridx, rval, rval, aptr, aidx, ap0, apk, ntc^2)
        _, _, _, cd = spgemm2(rptr, ridx, rval, rval, aptr, aidx, ap0, apd, ntc^2)
        push!(prols, pr)
        push!(mats, (ptr = cptr, idx = cidx, v0 = c0, vk = ck, vd = cd, dpos = diag_positions(cptr, cidx)))
        nt = ntc
    end
    return (mats = mats, prols = prols)
end

# ---------------------------------------------------------------- V-cycle

function setup(P, C, θ)
    sk = -(θ[1] + im * θ[2])                      # coefficient of K
    sd = -im * θ[3]                               # coefficient of D
    nl = length(C.mats)
    vals = Vector{Vector{ComplexF64}}(undef, nl)
    dinv = Vector{Vector{ComplexF64}}(undef, nl)
    for l in 1:nl
        M = C.mats[l]
        v = zeros(ComplexF64, length(M.v0))
        for q in eachindex(v)
            v[q] = M.v0[q] + sk * M.vk[q] + sd * M.vd[q]
        end
        d = zeros(ComplexF64, length(M.dpos))
        for i in eachindex(d)
            d[i] = 1 / v[M.dpos[i]]
        end
        vals[l] = v; dinv[l] = d
    end
    LU, perm = dense_lu(C.mats[nl], vals[nl])
    ns = [length(M.dpos) for M in C.mats]
    return (C = C, vals = vals, dinv = dinv, LU = LU, perm = perm, x = [zeros(ComplexF64, n) for n in ns],
            b = [zeros(ComplexF64, n) for n in ns], t = [zeros(ComplexF64, n) for n in ns])
end

"""Dense LU with partial pivoting of the coarsest matrix (pattern M, values v), as loops:
returns the factors in one matrix (unit lower L below the diagonal, U on and above) and the
row permutation."""
function dense_lu(M, v)
    n = length(M.dpos)
    F = zeros(ComplexF64, n, n)
    for i in 1:n, q in M.ptr[i]:(M.ptr[i+1]-1)
        F[i, M.idx[q]] = v[q]
    end
    perm = collect(1:n)
    for k in 1:n
        p = k                                     # pivot: largest |entry| in column k
        for i in k+1:n
            abs(F[i, k]) > abs(F[p, k]) && (p = i)
        end
        if p != k
            for j in 1:n
                F[k, j], F[p, j] = F[p, j], F[k, j]
            end
            perm[k], perm[p] = perm[p], perm[k]
        end
        for i in k+1:n
            F[i, k] /= F[k, k]
            for j in k+1:n
                F[i, j] -= F[i, k] * F[k, j]
            end
        end
    end
    return F, perm
end

"""x = M⁻¹ b with the factors from dense_lu."""
function lu_solve!(x, F, perm, b)
    n = length(x)
    for i in 1:n                                  # L y = P b
        s = b[perm[i]]
        for j in 1:i-1
            s -= F[i, j] * x[j]
        end
        x[i] = s
    end
    for i in n:-1:1                               # U x = y
        s = x[i]
        for j in i+1:n
            s -= F[i, j] * x[j]
        end
        x[i] = s / F[i, i]
    end
    return nothing
end

"""t = b - M x on one level (M given by its pattern and the values v)."""
function residual!(t, b, M, v, x)
    for i in eachindex(t)
        s = b[i]
        for q in M.ptr[i]:(M.ptr[i+1]-1)
            s -= v[q] * x[M.idx[q]]
        end
        t[i] = s
    end
    return nothing
end

"""One damped-Jacobi sweep x += ω D⁻¹ (b - M x), using t as work space."""
function jacobi!(x, b, M, v, dinv, ω, t)
    residual!(t, b, M, v, x)
    for i in eachindex(x)
        x[i] += ω * dinv[i] * t[i]
    end
    return nothing
end

"""One SOR sweep x[i] += ω (b - M x)[i] / M[i,i], in place, forward or backward."""
function sor!(x, b, M, v, dinv, ω, forward)
    n = length(x)
    for k in 1:n
        i = forward ? k : n + 1 - k
        s = b[i]
        for q in M.ptr[i]:(M.ptr[i+1]-1)
            s -= v[q] * x[M.idx[q]]
        end
        x[i] += ω * dinv[i] * s
    end
    return nothing
end

"""NSWEEPS smoothing sweeps (before the coarse correction if pre, else after)."""
function smooth!(x, b, M, v, dinv, ω, t, pre)
    for _ in 1:NSWEEPS
        SMOOTHER == :sor ? sor!(x, b, M, v, dinv, ω, pre) : jacobi!(x, b, M, v, dinv, ω, t)
    end
    return nothing
end

"""bc = Pᵀ r (scatter over P's rows)."""
function restrict!(bc, pr, r)
    fill!(bc, zero(ComplexF64))
    for i in eachindex(r), q in pr.pp[i]:(pr.pp[i+1]-1)
        bc[pr.pi[q]] += pr.pv[q] * r[i]
    end
    return nothing
end

"""x += w P xc."""
function prolong_add!(x, pr, xc, w)
    for i in eachindex(x)
        s = zero(ComplexF64)
        for q in pr.pp[i]:(pr.pp[i+1]-1)
            s += pr.pv[q] * xc[pr.pi[q]]
        end
        x[i] += w * s
    end
    return nothing
end

function precond!(z, r, P, S, θ)
    mats, prols = S.C.mats, S.C.prols
    nl = length(mats)
    S.b[1] .= r
    for l in 1:nl-1                               # down: pre-smooth, restrict the residual
        ω = l == 1 ? θ[4] : θ[5]
        fill!(S.x[l], zero(ComplexF64))
        smooth!(S.x[l], S.b[l], mats[l], S.vals[l], S.dinv[l], ω, S.t[l], true)
        residual!(S.t[l], S.b[l], mats[l], S.vals[l], S.x[l])
        restrict!(S.b[l+1], prols[l], S.t[l])
    end
    lu_solve!(S.x[nl], S.LU, S.perm, S.b[nl])     # coarsest level: exact solve
    for l in nl-1:-1:1                            # up: correct, post-smooth
        ω = l == 1 ? θ[4] : θ[5]
        prolong_add!(S.x[l], prols[l], S.x[l+1], θ[6])
        smooth!(S.x[l], S.b[l], mats[l], S.vals[l], S.dinv[l], ω, S.t[l], false)
    end
    z .= S.x[1]
    return nothing
end

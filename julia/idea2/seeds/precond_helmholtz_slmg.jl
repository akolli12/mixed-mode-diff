# Starting program for Helmholtz (frame "precond"): the shifted-Laplacian preconditioner
# (Erlangga, Vuik & Oosterlee 2004), approximately inverted by one geometric multigrid V-cycle.
#
# M = L - (α + iβ) diag(k2): the Helmholtz operator with k² replaced by (α + iβ) k², i.e.
# M = A + s diag(k2) with s = (1 - α) - iβ. α = 1, β = 0 gives A itself; the textbook choice
# is α = 1, β = 0.5 (a damped problem that multigrid can solve).
#
# prepare(P) (no θ, not differentiated) builds the hierarchy on the nt x nt node grid: the
# coarse nodes are every other node in each direction, interpolation is bilinear (zero
# beyond the outer boundary), and the coarse operators are Galerkin products, computed for
# the two parts separately, Pᵀ A P and Pᵀ diag(k2) P, on the same sparsity pattern, so setup
# only has to combine them with s (cheap and differentiable). Coarsening stops at
# MAX_COARSEST_SIDE nodes per side.
#
# precond! applies one V-cycle from z = 0: NSWEEPS smoothing steps before and after the
# coarse correction on every level, and an exact solve on the coarsest level (at most
# MAX_COARSEST_SIDE^2 unknowns). Its matrix depends on θ, so setup factorises it with
# Gaussian elimination written as loops (partial pivoting), which Enzyme differentiates;
# a library factorisation (lu, \) could not be differentiated.
# The smoother is alternating line Gauss–Seidel (SMOOTHER = :line): one step solves every
# x-line (a tridiagonal system along x, other couplings from the current values) in order,
# then every y-line, with relaxation weight ω. Point smoothers (damped Jacobi, SOR) fail on
# this operator: the PML's complex stretching makes it strongly anisotropic there, and the
# V-cycle with them does not converge (diagnose_helmholtz_mg.jl, 2026-12-02). Line
# relaxation in both directions is the standard remedy for anisotropy with standard
# coarsening. (tests/precond_helmholtz_slmg_damped.jl instead replaced the PML by damping in
# M: its multigrid converged, but M became a much worse preconditioner.)
# θ = (α, β, smoother weight on the finest level, on the other levels, coarse-correction weight).

const THETA0 = [1.0, 1.0, 0.8, 0.8, 1.0]       # β = 1: with β = 0.5 the V-cycle diverges from 8 wavelengths on (sweep-helmholtz-mg3.log)
const LOWER = [-1.0, 0.0, 0.1, 0.1, 0.3]
const UPPER = [1.5, 1.5, 1.5, 1.5, 2.0]                # α up to 1.5: tuning pushed it against 1.0
const THETA_NAMES = ["shift_real_alpha", "shift_imag_beta", "fine_smoother_weight", "coarse_smoother_weight",
                     "coarse_correction_weight"]

const MAX_COARSEST_SIDE = 10
const MAX_LEVELS = 10
const NSWEEPS = 1                                 # smoothing sweeps before and after the coarse correction
const SMOOTHER = :line                            # :line (alternating line Gauss–Seidel), :jacobi or :sor

const Mat = NamedTuple{(:ptr, :idx, :v0, :vk, :dpos, :side, :pw, :pe, :ps, :pn),
                       Tuple{Vector{Int},Vector{Int},Vector{ComplexF64},Vector{ComplexF64},Vector{Int},
                             Int,Vector{Int},Vector{Int},Vector{Int},Vector{Int}}}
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

"""Positions of each row's west/east/south/north neighbour entries on a side x side grid
(0 where there is none)."""
function neighbour_positions(ptr, idx, side)
    n = side * side
    pw = zeros(Int, n); pe = zeros(Int, n); ps = zeros(Int, n); pn = zeros(Int, n)
    for j in 1:side, i in 1:side
        r = i + side * (j - 1)
        for q in ptr[r]:(ptr[r+1]-1)
            c = idx[q]
            i > 1 && c == r - 1 && (pw[r] = q)
            i < side && c == r + 1 && (pe[r] = q)
            j > 1 && c == r - side && (ps[r] = q)
            j < side && c == r + side && (pn[r] = q)
        end
    end
    return pw, pe, ps, pn
end

function make_level(ptr, idx, v0, vk, side)
    pw, pe, ps, pn = neighbour_positions(ptr, idx, side)
    return (ptr = ptr, idx = idx, v0 = v0, vk = vk, dpos = diag_positions(ptr, idx), side = side,
            pw = pw, pe = pe, ps = ps, pn = pn)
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

function prepare(P)
    nt = P.nt
    # finest level: A's columns are its rows (A is complex symmetric); diag(k2) on A's pattern
    ptr, idx, v0 = copy(P.A.colptr), copy(P.A.rowval), copy(P.A.nzval)
    vk = zeros(ComplexF64, length(v0))
    for i in 1:P.n, q in ptr[i]:(ptr[i+1]-1)
        idx[q] == i && (vk[q] = P.k2[i])
    end
    mats = Mat[make_level(ptr, idx, v0, vk, nt)]
    prols = Prol[]
    while nt > MAX_COARSEST_SIDE && nt ÷ 2 >= 3 && length(mats) < MAX_LEVELS
        ntc = nt ÷ 2
        pr = interpolation(nt, ntc)
        M = mats[end]
        # A P and K P (fine x coarse), then Pᵀ (A P) and Pᵀ (K P)
        aptr, aidx, ap0, apk = spgemm2(M.ptr, M.idx, M.v0, M.vk, pr.pp, pr.pi, pr.pv, pr.pv, ntc^2)
        rptr, ridx, rval = transpose_rows(pr.pp, pr.pi, pr.pv, ntc^2)
        cptr, cidx, c0, ck = spgemm2(rptr, ridx, rval, rval, aptr, aidx, ap0, apk, ntc^2)
        push!(prols, pr)
        push!(mats, make_level(cptr, cidx, c0, ck, ntc))
        nt = ntc
    end
    return (mats = mats, prols = prols)
end

# ---------------------------------------------------------------- V-cycle

function setup(P, C, θ)
    s = (1 - θ[1]) - im * θ[2]
    nl = length(C.mats)
    vals = Vector{Vector{ComplexF64}}(undef, nl)
    dinv = Vector{Vector{ComplexF64}}(undef, nl)
    for l in 1:nl
        M = C.mats[l]
        v = zeros(ComplexF64, length(M.v0))
        for q in eachindex(v)
            v[q] = M.v0[q] + s * M.vk[q]
        end
        d = zeros(ComplexF64, length(M.dpos))
        for i in eachindex(d)
            d[i] = 1 / v[M.dpos[i]]
        end
        vals[l] = v; dinv[l] = d
    end
    LU, perm = dense_lu(C.mats[nl], vals[nl])
    ns = [length(M.dpos) for M in C.mats]
    sides = [M.side for M in C.mats]
    LX = [line_factors(C.mats[l], vals[l], true) for l in 1:nl]      # tridiagonal factors of every line
    LY = [line_factors(C.mats[l], vals[l], false) for l in 1:nl]
    return (C = C, vals = vals, dinv = dinv, LU = LU, perm = perm, x = [zeros(ComplexF64, n) for n in ns],
            b = [zeros(ComplexF64, n) for n in ns], t = [zeros(ComplexF64, n) for n in ns],
            LX = LX, LY = LY, w = [zeros(ComplexF64, m) for m in sides])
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

"""LU factors (Thomas algorithm, no pivoting) of the tridiagonal part of every x-line (xdir)
or y-line of a level: for each row r, the multiplier f[r], 1/(modified diagonal) d[r] and the
super-diagonal entry c[r]. They depend on θ only, so setup computes them once."""
function line_factors(M, v, xdir)
    m = M.side
    f = zeros(ComplexF64, m * m); d = zeros(ComplexF64, m * m); c = zeros(ComplexF64, m * m)
    for line in 1:m
        prev = 0
        for k in 1:m
            r = xdir ? k + m * (line - 1) : line + m * (k - 1)
            plo = xdir ? M.pw[r] : M.ps[r]
            phi = xdir ? M.pe[r] : M.pn[r]
            a = plo > 0 ? v[plo] : zero(ComplexF64)
            c[r] = phi > 0 ? v[phi] : zero(ComplexF64)
            dd = v[M.dpos[r]]
            if k > 1
                f[r] = a * d[prev]                # a / (previous modified diagonal)
                dd -= f[r] * c[prev]
            end
            d[r] = 1 / dd
            prev = r
        end
    end
    return (f = f, d = d, c = c)
end

"""One line Gauss–Seidel sweep over all x-lines (xdir) or y-lines, in order, with relaxation
weight ω: each line's tridiagonal part (diagonal and the two in-line neighbours) is solved
exactly with the factors L, the other couplings use the current values of x; y is work space."""
function line_sweep!(x, b, M, v, ω, L, y, xdir)
    m = M.side
    for line in 1:m
        prev = 0
        for k in 1:m                              # right-hand side and forward substitution
            r = xdir ? k + m * (line - 1) : line + m * (k - 1)
            plo = xdir ? M.pw[r] : M.ps[r]
            phi = xdir ? M.pe[r] : M.pn[r]
            s = b[r]
            for q in M.ptr[r]:(M.ptr[r+1]-1)
                s -= v[q] * x[M.idx[q]]
            end
            s += v[M.dpos[r]] * x[r]              # add back the in-line part
            if plo > 0
                s += v[plo] * x[M.idx[plo]]
            end
            if phi > 0
                s += v[phi] * x[M.idx[phi]]
            end
            y[k] = k > 1 ? s - L.f[r] * y[k-1] : s
            prev = r
        end
        nxt = zero(ComplexF64)
        for k in m:-1:1                           # back substitution and relaxation
            r = xdir ? k + m * (line - 1) : line + m * (k - 1)
            sol = (y[k] - L.c[r] * nxt) * L.d[r]
            nxt = sol
            x[r] += ω * (sol - x[r])
        end
    end
    return nothing
end

"""NSWEEPS smoothing steps (before the coarse correction if pre, else after). For :line, one
step is x-lines then y-lines before, y-lines then x-lines after."""
function smooth!(x, b, M, v, dinv, ω, t, LX, LY, y, pre)
    for _ in 1:NSWEEPS
        if SMOOTHER == :line
            pre ? line_sweep!(x, b, M, v, ω, LX, y, true) : line_sweep!(x, b, M, v, ω, LY, y, false)
            pre ? line_sweep!(x, b, M, v, ω, LY, y, false) : line_sweep!(x, b, M, v, ω, LX, y, true)
        elseif SMOOTHER == :sor
            sor!(x, b, M, v, dinv, ω, pre)
        else
            jacobi!(x, b, M, v, dinv, ω, t)
        end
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
        ω = l == 1 ? θ[3] : θ[4]
        fill!(S.x[l], zero(ComplexF64))
        smooth!(S.x[l], S.b[l], mats[l], S.vals[l], S.dinv[l], ω, S.t[l], S.LX[l], S.LY[l], S.w[l], true)
        residual!(S.t[l], S.b[l], mats[l], S.vals[l], S.x[l])
        restrict!(S.b[l+1], prols[l], S.t[l])
    end
    lu_solve!(S.x[nl], S.LU, S.perm, S.b[nl])     # coarsest level: exact solve
    for l in nl-1:-1:1                            # up: correct, post-smooth
        ω = l == 1 ? θ[3] : θ[4]
        prolong_add!(S.x[l], prols[l], S.x[l+1], θ[5])
        smooth!(S.x[l], S.b[l], mats[l], S.vals[l], S.dinv[l], ω, S.t[l], S.LX[l], S.LY[l], S.w[l], false)
    end
    z .= S.x[1]
    return nothing
end

# Strong starting program for the "precond" frame: smoothed-aggregation algebraic multigrid,
# one V-cycle per application, written in plain Julia within the harness rules.
#
# prepare(P) builds the hierarchy (no θ, not differentiated): on each level, a strength graph
# (|a_ij| ≥ ε √(a_ii a_jj), ε = 0.08 on every level, as in the best library AMG setting), greedy
# aggregation, a tentative prolongation from the near-null-space vector B (constants on the
# finest level, the aggregates' norms on coarser ones) smoothed once by damped Jacobi with
# local weighting (ω = 4/3 / Σ_j |a_ij| per row, AlgebraicMultigrid.jl's default), and the Galerkin
# coarse matrix Pᵀ A P, until at most MAX_COARSE unknowns remain; the coarsest matrix is
# factorised (dense Cholesky). Matrices are stored as plain row-pointer/column/value vectors,
# prolongations as one row per fine unknown (restriction = Pᵀ is applied by scattering).
#
# precond! applies one V-cycle with x0 = 0: on each level one forward SOR sweep, restriction of
# the residual, the coarse correction, and one backward SOR sweep after it (still symmetric).
# This matches the best-configured AlgebraicMultigrid.jl setting on channels (ε = 0.08,
# forward/backward Gauss–Seidel; docs/idea2_phase2.md, section 8).
# θ = (fine-level SOR weight, SOR weight on coarser levels, coarse-correction weight);
# THETA0 = [1, 1, 1] is the V-cycle with forward/backward Gauss–Seidel smoothing.

const THETA0 = [1.0, 1.0, 1.0]
const LOWER = [0.5, 0.5, 0.5]
const UPPER = [1.9, 1.9, 2.0]
const THETA_NAMES = ["fine_sor_weight", "coarse_sor_weight", "coarse_correction_weight"]

const MAX_COARSE = 100
const MAX_LEVELS = 10

# ---------------------------------------------------------------- hierarchy (prepare only)

"""Strength graph: for each unknown, its strongly connected neighbours."""
function strong_neighbours(ptr, idx, val, dg, eps)
    n = length(dg)
    nb = [Int[] for _ in 1:n]
    for i in 1:n, q in ptr[i]:(ptr[i+1]-1)
        j = idx[q]
        j != i && abs(val[q]) >= eps * sqrt(abs(dg[i] * dg[j])) && push!(nb[i], j)
    end
    return nb
end

"""Greedy aggregation (three passes): aggregate index of each unknown, and the count."""
function aggregate(nb)
    n = length(nb)
    agg = zeros(Int, n)
    na = 0
    for i in 1:n                                # 1: whole free neighbourhoods
        agg[i] == 0 && all(j -> agg[j] == 0, nb[i]) || continue
        na += 1
        agg[i] = na
        for j in nb[i]
            agg[j] = na
        end
    end
    tmp = copy(agg)
    for i in 1:n                                # 2: join a neighbouring aggregate
        agg[i] == 0 || continue
        for j in nb[i]
            if tmp[j] > 0
                agg[i] = tmp[j]
                break
            end
        end
    end
    for i in 1:n                                # 3: leftovers form new aggregates
        agg[i] == 0 || continue
        na += 1
        agg[i] = na
        for j in nb[i]
            agg[j] == 0 && (agg[j] = na)
        end
    end
    return agg, na
end

"""Upper bound on the spectral radius of D⁻¹A (Gershgorin: largest row sum of |D⁻¹A|)."""
function spectral_radius(ptr, idx, val, dg)
    ρ = 0.0
    for i in eachindex(dg)
        s = 0.0
        for q in ptr[i]:(ptr[i+1]-1)
            s += abs(val[q])
        end
        ρ = max(ρ, s / abs(dg[i]))
    end
    return ρ
end

"""Sparse product of two row-stored matrices (row pointers, columns, values), the second with
ncols columns, using a dense marker per row."""
function spgemm(aptr, aidx, aval, bptr, bidx, bval, ncols)
    n = length(aptr) - 1
    pos = zeros(Int, ncols)
    cptr = ones(Int, n + 1); cidx = Int[]; cval = Float64[]
    for i in 1:n
        start = length(cidx)
        for q in aptr[i]:(aptr[i+1]-1), r in bptr[aidx[q]]:(bptr[aidx[q]+1]-1)
            c = bidx[r]; v = aval[q] * bval[r]
            if pos[c] > start
                cval[pos[c]] += v
            else
                push!(cidx, c); push!(cval, v); pos[c] = length(cidx)
            end
        end
        cptr[i+1] = length(cidx) + 1
    end
    return cptr, cidx, cval
end

"""Transpose of a row-stored matrix with ncols columns."""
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

"""One coarsening step: the smoothed prolongation (row per fine unknown), Pᵀ A P, and the
coarse near-null-space vector. B is the level's near-null-space vector (ones on the finest
level); the tentative prolongation is B restricted to each aggregate and normalised, and the
coarse B holds the aggregates' norms (as in AlgebraicMultigrid.jl's fit_candidates)."""
function coarsen(ptr, idx, val, dg, B, eps)
    n = length(dg)
    agg, nc = aggregate(strong_neighbours(ptr, idx, val, dg, eps))
    nrm = zeros(nc)
    for i in 1:n
        nrm[agg[i]] += B[i]^2
    end
    nrm .= sqrt.(nrm)
    t = [B[i] / nrm[agg[i]] for i in 1:n]                  # tentative P: B per aggregate, normalised
    # P = (I - ω D_abs⁻¹ A) T, row by row, with ω = 4/3 and D_abs the row sums of |A|
    # (local weighting, AlgebraicMultigrid.jl's default for smoothed aggregation)
    pos = zeros(Int, nc)
    pp = ones(Int, n + 1); pi = Int[]; pv = Float64[]
    for i in 1:n
        start = length(pi)
        rabs = 0.0
        for q in ptr[i]:(ptr[i+1]-1)
            rabs += abs(val[q])
        end
        ω = 4.0 / 3.0 / rabs
        for q in ptr[i]:(ptr[i+1]-1)
            j = idx[q]; c = agg[j]
            v = (j == i ? t[i] : 0.0) - ω * val[q] * t[j]
            if pos[c] > start
                pv[pos[c]] += v
            else
                push!(pi, c); push!(pv, v); pos[c] = length(pi)
            end
        end
        pp[i+1] = length(pi) + 1
    end
    apptr, apidx, apval = spgemm(ptr, idx, val, pp, pi, pv, nc)
    rptr, ridx, rval = transpose_rows(pp, pi, pv, nc)
    cptr, cidx, cval = spgemm(rptr, ridx, rval, apptr, apidx, apval, nc)
    cdg = zeros(nc)
    for i in 1:nc, q in cptr[i]:(cptr[i+1]-1)
        cidx[q] == i && (cdg[i] += cval[q])
    end
    return (pp = pp, pi = pi, pv = pv), (cptr, cidx, cval, cdg), nrm
end

function prepare(P)
    A = P.A                                     # symmetric, so its columns are its rows
    ptr, idx, val, dg = copy(A.colptr), copy(A.rowval), copy(A.nzval), copy(P.diag)
    levels = NamedTuple{(:ptr, :idx, :val, :dg, :pp, :pi, :pv),
                        Tuple{Vector{Int},Vector{Int},Vector{Float64},Vector{Float64},Vector{Int},Vector{Int},Vector{Float64}}}[]
    eps = 0.08
    B = ones(length(dg))                        # near-null space: constants on the finest level
    while length(dg) > MAX_COARSE && length(levels) < MAX_LEVELS - 1
        pr, (cptr, cidx, cval, cdg), Bc = coarsen(ptr, idx, val, dg, B, eps)
        length(cdg) >= length(dg) && break      # aggregation stalled
        push!(levels, (ptr = ptr, idx = idx, val = val, dg = dg, pp = pr.pp, pi = pr.pi, pv = pr.pv))
        ptr, idx, val, dg, B = cptr, cidx, cval, cdg, Bc
    end
    nc = length(dg)
    Ac = zeros(nc, nc)
    for i in 1:nc, q in ptr[i]:(ptr[i+1]-1)
        Ac[i, idx[q]] = val[q]
    end
    return (levels = levels, F = cholesky(Symmetric(Ac)), nc = nc)
end

# ---------------------------------------------------------------- V-cycle

function setup(P, C, θ)
    ns = [length(l.dg) for l in C.levels]
    return (C = C, x = [zeros(n) for n in ns], b = [zeros(n) for n in ns], r = [zeros(n) for n in ns],
            xc = zeros(C.nc), bc = zeros(C.nc))
end

"""One SOR sweep on level L for L x = b (forward or backward), weight ω."""
function sor!(x, b, L, ω, forward)
    n = length(x)
    for k in 1:n
        i = forward ? k : n + 1 - k
        s = b[i]
        for q in L.ptr[i]:(L.ptr[i+1]-1)
            s -= L.val[q] * x[L.idx[q]]
        end
        x[i] += ω * s / L.dg[i]
    end
    return nothing
end

function residual!(r, b, L, x)
    for i in eachindex(r)
        s = b[i]
        for q in L.ptr[i]:(L.ptr[i+1]-1)
            s -= L.val[q] * x[L.idx[q]]
        end
        r[i] = s
    end
    return nothing
end

"""bc = Pᵀ r (scatter over P's rows)."""
function restrict!(bc, L, r)
    fill!(bc, 0.0)
    for i in eachindex(r), q in L.pp[i]:(L.pp[i+1]-1)
        bc[L.pi[q]] += L.pv[q] * r[i]
    end
    return nothing
end

"""x += w P xc."""
function prolong_add!(x, L, xc, w)
    for i in eachindex(x)
        s = 0.0
        for q in L.pp[i]:(L.pp[i+1]-1)
            s += L.pv[q] * xc[L.pi[q]]
        end
        x[i] += w * s
    end
    return nothing
end

function precond!(z, r, P, S, θ)
    levels = S.C.levels
    nl = length(levels)
    S.b[1] .= r
    for l in 1:nl                               # down: pre-smooth, restrict the residual
        L = levels[l]; ω = l == 1 ? θ[1] : θ[2]
        fill!(S.x[l], 0.0)
        sor!(S.x[l], S.b[l], L, ω, true)
        residual!(S.r[l], S.b[l], L, S.x[l])
        restrict!(l < nl ? S.b[l+1] : S.bc, L, S.r[l])
    end
    ldiv!(S.xc, S.C.F, S.bc)                    # coarsest level: exact solve
    for l in nl:-1:1                            # up: correct, post-smooth
        L = levels[l]; ω = l == 1 ? θ[1] : θ[2]
        prolong_add!(S.x[l], L, l < nl ? S.x[l+1] : S.xc, θ[3])
        sor!(S.x[l], S.b[l], L, ω, false)       # backward after forward before: keeps the V-cycle symmetric
    end
    z .= S.x[1]
    return nothing
end

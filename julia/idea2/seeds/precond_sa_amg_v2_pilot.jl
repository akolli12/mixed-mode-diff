# Second starting program for Phase 2: the best program (call 5) of pilot-amgv2-channels256-precond-ours-sonnet-explore,
# i.e. precond_sa_amg_v2.jl after a 5-call Sonnet 5.5 pilot (mostly a larger coarsest level).
# Tuned theta at the time: [1.0323590611451752, 1.1762407392011798, 1.0426874344097277]

const THETA0 = [1.03016, 1.20634, 1.03666]
const LOWER = [0.5, 0.5, 0.5]
const UPPER = [1.9, 1.9, 2.2]
const THETA_NAMES = ["fine_sor_weight", "coarse_sor_weight", "coarse_correction_weight"]

const MAX_COARSE = 700
const MAX_LEVELS = 10

function strong_neighbours(ptr, idx, val, dg, eps)
    n = length(dg)
    nb = [Int[] for _ in 1:n]
    for i in 1:n, q in ptr[i]:(ptr[i+1]-1)
        j = idx[q]
        j != i && abs(val[q]) >= eps * sqrt(abs(dg[i] * dg[j])) && push!(nb[i], j)
    end
    return nb
end

function aggregate(nb)
    n = length(nb)
    agg = zeros(Int, n)
    na = 0
    for i in 1:n
        agg[i] == 0 && all(j -> agg[j] == 0, nb[i]) || continue
        na += 1
        agg[i] = na
        for j in nb[i]
            agg[j] = na
        end
    end
    tmp = copy(agg)
    for i in 1:n
        agg[i] == 0 || continue
        for j in nb[i]
            if tmp[j] > 0
                agg[i] = tmp[j]
                break
            end
        end
    end
    for i in 1:n
        agg[i] == 0 || continue
        na += 1
        agg[i] = na
        for j in nb[i]
            agg[j] == 0 && (agg[j] = na)
        end
    end
    return agg, na
end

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

function coarsen(ptr, idx, val, dg, B, eps)
    n = length(dg)
    agg, nc = aggregate(strong_neighbours(ptr, idx, val, dg, eps))
    nrm = zeros(nc)
    for i in 1:n
        nrm[agg[i]] += B[i]^2
    end
    nrm .= sqrt.(nrm)
    t = [B[i] / nrm[agg[i]] for i in 1:n]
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
    A = P.A
    ptr, idx, val, dg = copy(A.colptr), copy(A.rowval), copy(A.nzval), copy(P.diag)
    levels = NamedTuple{(:ptr, :idx, :val, :dg, :pp, :pi, :pv),
                        Tuple{Vector{Int},Vector{Int},Vector{Float64},Vector{Float64},Vector{Int},Vector{Int},Vector{Float64}}}[]
    eps = 0.08
    B = ones(length(dg))
    while length(dg) > MAX_COARSE && length(levels) < MAX_LEVELS - 1
        pr, (cptr, cidx, cval, cdg), Bc = coarsen(ptr, idx, val, dg, B, eps)
        length(cdg) >= length(dg) && break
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

function setup(P, C, θ)
    ns = [length(l.dg) for l in C.levels]
    return (C = C, x = [zeros(n) for n in ns], b = [zeros(n) for n in ns], r = [zeros(n) for n in ns],
            xc = zeros(C.nc), bc = zeros(C.nc))
end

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

function restrict!(bc, L, r)
    fill!(bc, 0.0)
    for i in eachindex(r), q in L.pp[i]:(L.pp[i+1]-1)
        bc[L.pi[q]] += L.pv[q] * r[i]
    end
    return nothing
end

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
    for l in 1:nl
        L = levels[l]; ω = l == 1 ? θ[1] : θ[2]
        fill!(S.x[l], 0.0)
        sor!(S.x[l], S.b[l], L, ω, true)
        residual!(S.r[l], S.b[l], L, S.x[l])
        restrict!(l < nl ? S.b[l+1] : S.bc, L, S.r[l])
    end
    ldiv!(S.xc, S.C.F, S.bc)
    for l in nl:-1:1
        L = levels[l]; ω = l == 1 ? θ[1] : θ[2]
        prolong_add!(S.x[l], L, l < nl ? S.x[l+1] : S.xc, θ[3])
        sor!(S.x[l], S.b[l], L, ω, false)
    end
    z .= S.x[1]
    return nothing
end

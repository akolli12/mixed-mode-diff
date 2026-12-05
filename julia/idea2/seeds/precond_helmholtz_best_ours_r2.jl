# Starting program for the "continue from the best" Helmholtz runs (step 18b, 2026-12-04):
# the best program of results/idea2/helmholtz-inclusions-ours-sonnet-r2 (call 13, test score 3.235
# rescored), unchanged except THETA0 = its Enzyme-tuned values, so every mode, llm_only included,
# starts from the same strong program.
#
const THETA0 = [1.11893, 0.0894972, 0.948984, 0.352084, 1.37529, 0.170677, 0.0981473, 0.846781]
const LOWER = [-1.0, 0.0, 0.1, 0.1, 0.3, -0.3, -0.6, 0.3]
const UPPER = [1.5, 1.5, 1.6, 1.6, 2.5, 1.5, 0.6, 2.5]
const THETA_NAMES = ["shift_real_alpha", "shift_imag_beta", "fine_smoother_weight", "coarse_smoother_weight",
                     "coarse_correction_weight", "coarse_extra_beta", "coarse_correction_phase",
                     "deep_correction_weight"]

const MAX_COARSEST_SIDE = 10
const MAX_LEVELS = 10

const Mat = NamedTuple{(:ptr, :idx, :v0, :vk, :dpos, :side, :pw, :pe, :ps, :pn),
                       Tuple{Vector{Int},Vector{Int},Vector{ComplexF64},Vector{ComplexF64},Vector{Int},
                             Int,Vector{Int},Vector{Int},Vector{Int},Vector{Int}}}
const Prol = NamedTuple{(:pp, :pi, :pv), Tuple{Vector{Int},Vector{Int},Vector{Float64}}}

function diag_positions(ptr, idx)
    n = length(ptr) - 1
    d = zeros(Int, n)
    for i in 1:n, q in ptr[i]:(ptr[i+1]-1)
        idx[q] == i && (d[i] = q)
    end
    return d
end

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
        aptr, aidx, ap0, apk = spgemm2(M.ptr, M.idx, M.v0, M.vk, pr.pp, pr.pi, pr.pv, pr.pv, ntc^2)
        rptr, ridx, rval = transpose_rows(pr.pp, pr.pi, pr.pv, ntc^2)
        cptr, cidx, c0, ck = spgemm2(rptr, ridx, rval, rval, aptr, aidx, ap0, apk, ntc^2)
        push!(prols, pr)
        push!(mats, make_level(cptr, cidx, c0, ck, ntc))
        nt = ntc
    end
    return (mats = mats, prols = prols)
end

function setup(P, C, θ)
    nl = length(C.mats)
    vals = Vector{Vector{ComplexF64}}(undef, nl)
    for l in 1:nl
        M = C.mats[l]
        s = (1 - θ[1]) - im * (l > 1 ? θ[2] + θ[6] : θ[2])
        v = zeros(ComplexF64, length(M.v0))
        for q in eachindex(v)
            v[q] = M.v0[q] + s * M.vk[q]
        end
        vals[l] = v
    end
    LU, perm = dense_lu(C.mats[nl], vals[nl])
    ns = [length(M.dpos) for M in C.mats]
    sides = [M.side for M in C.mats]
    LX = [line_factors(C.mats[l], vals[l], true) for l in 1:nl]
    LY = [line_factors(C.mats[l], vals[l], false) for l in 1:nl]
    return (C = C, vals = vals, LU = LU, perm = perm, x = [zeros(ComplexF64, n) for n in ns],
            b = [zeros(ComplexF64, n) for n in ns], t = [zeros(ComplexF64, n) for n in ns],
            LX = LX, LY = LY, w = [zeros(ComplexF64, m) for m in sides])
end

function dense_lu(M, v)
    n = length(M.dpos)
    F = zeros(ComplexF64, n, n)
    for i in 1:n, q in M.ptr[i]:(M.ptr[i+1]-1)
        F[i, M.idx[q]] = v[q]
    end
    perm = collect(1:n)
    for k in 1:n
        p = k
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

function lu_solve!(x, F, perm, b)
    n = length(x)
    for i in 1:n
        s = b[perm[i]]
        for j in 1:i-1
            s -= F[i, j] * x[j]
        end
        x[i] = s
    end
    for i in n:-1:1
        s = x[i]
        for j in i+1:n
            s -= F[i, j] * x[j]
        end
        x[i] = s / F[i, i]
    end
    return nothing
end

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
                f[r] = a * d[prev]
                dd -= f[r] * c[prev]
            end
            d[r] = 1 / dd
            prev = r
        end
    end
    return (f = f, d = d, c = c)
end

function line_sweep!(x, b, M, v, ω, L, y, xdir)
    m = M.side
    for line in 1:m
        for k in 1:m
            r = xdir ? k + m * (line - 1) : line + m * (k - 1)
            plo = xdir ? M.pw[r] : M.ps[r]
            phi = xdir ? M.pe[r] : M.pn[r]
            s = b[r]
            for q in M.ptr[r]:(M.ptr[r+1]-1)
                s -= v[q] * x[M.idx[q]]
            end
            s += v[M.dpos[r]] * x[r]
            if plo > 0
                s += v[plo] * x[M.idx[plo]]
            end
            if phi > 0
                s += v[phi] * x[M.idx[phi]]
            end
            y[k] = k > 1 ? s - L.f[r] * y[k-1] : s
        end
        nxt = zero(ComplexF64)
        for k in m:-1:1
            r = xdir ? k + m * (line - 1) : line + m * (k - 1)
            sol = (y[k] - L.c[r] * nxt) * L.d[r]
            nxt = sol
            x[r] += ω * (sol - x[r])
        end
    end
    return nothing
end

function restrict!(bc, pr, r)
    fill!(bc, zero(ComplexF64))
    for i in eachindex(r), q in pr.pp[i]:(pr.pp[i+1]-1)
        bc[pr.pi[q]] += pr.pv[q] * r[i]
    end
    return nothing
end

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

function cycle!(l, S, θ)
    mats, prols = S.C.mats, S.C.prols
    nl = length(mats)
    if l == nl
        lu_solve!(S.x[nl], S.LU, S.perm, S.b[nl])
        return nothing
    end
    cw = l == 1 ? θ[5] + im * θ[7] : θ[8] + im * θ[7]
    ω = l == 1 ? θ[3] : θ[4]
    line_sweep!(S.x[l], S.b[l], mats[l], S.vals[l], ω, S.LX[l], S.w[l], true)
    residual!(S.t[l], S.b[l], mats[l], S.vals[l], S.x[l])
    restrict!(S.b[l+1], prols[l], S.t[l])
    fill!(S.x[l+1], zero(ComplexF64))
    cycle!(l + 1, S, θ)
    if l + 1 <= 3 && l + 1 < nl
        cycle!(l + 1, S, θ)
    end
    prolong_add!(S.x[l], prols[l], S.x[l+1], cw)
    line_sweep!(S.x[l], S.b[l], mats[l], S.vals[l], ω, S.LY[l], S.w[l], false)
    return nothing
end

function precond!(z, r, P, S, θ)
    S.b[1] .= r
    fill!(S.x[1], zero(ComplexF64))
    cycle!(1, S, θ)
    z .= S.x[1]
    return nothing
end

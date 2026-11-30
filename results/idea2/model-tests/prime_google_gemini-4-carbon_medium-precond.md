We replace the fine-grid polynomial preconditioner with an exact Red-Black Schur complement reduction coupled to a Classical Ruge-Stüben Algebraic Multigrid (AMG) V-cycle and an exact dense coarse Cholesky inverse. Because the 5-point finite-volume matrix is bipartite, eliminating all Red unknowns ($4096 \to 2048$) is exact, preserves SPD M-matrix structure without contrast degradation, and costs less than one `matvec!`. On the reduced 2048-unknown Black system, we build a CF-ordered Ruge-Stüben AMG hierarchy in `prepare(P)` (using strength-of-connection C/F splitting with Pass-2 F-F repair and truncated harmonic interpolation, which follows thin meandering high-$k$ channels without merging separate channels across background barriers) down to $\le 160$ unknowns, where the coarsest operator is inverted once via dense Cholesky. Tunable parameters $\theta$ adjust separate C-point and F-point symmetric SOR relaxation weights and coarse-grid over-correction factors across the hierarchy while keeping the preconditioner strictly symmetric positive definite.

```julia
using LinearAlgebra

const THETA0 = [
    1.05, 1.05, 1.02,          # Level 1: ωC, ωF, γ
    1.05, 1.05, 1.05, 1.05, 1.02, # Level 2: ωC1, ωF1, ωC2, ωF2, γ
    1.05, 1.05, 1.05, 1.05, 1.02, # Level 3+: ωC1, ωF1, ωC2, ωF2, γ
    1.02                       # Red-Black coarse balance γ0
]
const LOWER = [
    0.40, 0.40, 0.60,
    0.40, 0.40, 0.40, 0.40, 0.60,
    0.40, 0.40, 0.40, 0.40, 0.60,
    0.60
]
const UPPER = [
    1.85, 1.85, 1.50,
    1.85, 1.85, 1.85, 1.85, 1.50,
    1.85, 1.85, 1.85, 1.85, 1.50,
    1.50
]
const THETA_NAMES = [
    "w1_C", "w1_F", "g1",
    "w2_C1", "w2_F1", "w2_C2", "w2_F2", "g2",
    "w3_C1", "w3_F1", "w3_C2", "w3_F2", "g3",
    "g0_rb"
]

struct AMGLevel
    n::Int
    nC::Int
    nF::Int
    diag::Vector{Float64}
    dinv::Vector{Float64}
    L_ptr::Vector{Int32}
    L_col::Vector{Int32}
    L_val::Vector{Float64}
    U_ptr::Vector{Int32}
    U_col::Vector{Int32}
    U_val::Vector{Float64}
    W_ptr::Vector{Int32}
    W_col::Vector{Int32}
    W_val::Vector{Float64}
    WT_ptr::Vector{Int32}
    WT_col::Vector{Int32}
    WT_val::Vector{Float64}
end

struct PrecondCache
    nR::Int
    nB::Int
    r2f::Vector{Int32}
    dinv_red::Vector{Float64}
    b2f::Vector{Int32}
    rb1::Vector{Int32}
    rb2::Vector{Int32}
    rb3::Vector{Int32}
    rb4::Vector{Int32}
    tb1::Vector{Float64}
    tb2::Vector{Float64}
    tb3::Vector{Float64}
    tb4::Vector{Float64}
    br1::Vector{Int32}
    br2::Vector{Int32}
    br3::Vector{Int32}
    br4::Vector{Int32}
    tr1::Vector{Float64}
    tr2::Vector{Float64}
    tr3::Vector{Float64}
    tr4::Vector{Float64}
    levels::Vector{AMGLevel}
    nc::Int
    Ac_inv::Matrix{Float64}
end

struct PrecondState
    C::PrecondCache
    ur::Vector{Float64}
    r_buf::Vector{Vector{Float64}}
    z_buf::Vector{Vector{Float64}}
    res_buf::Vector{Vector{Float64}}
end

@inline function bucket_insert!(head::Vector{Int32}, prev::Vector{Int32}, next::Vector{Int32}, i::Int32, b::Int)
    h = head[b]
    prev[i] = Int32(0)
    next[i] = h
    if h != 0
        prev[h] = i
    end
    head[b] = i
    return nothing
end

@inline function bucket_remove!(head::Vector{Int32}, prev::Vector{Int32}, next::Vector{Int32}, i::Int32, b::Int)
    p = prev[i]
    nx = next[i]
    if p != 0
        next[p] = nx
    else
        head[b] = nx
    end
    if nx != 0
        prev[nx] = p
    end
    prev[i] = Int32(0)
    next[i] = Int32(0)
    return nothing
end

function transpose_csr(nrows::Int, ncols::Int, ptr::Vector{Int32}, col::Vector{Int32}, val::Vector{Float64})
    nnz = length(col)
    t_ptr = zeros(Int32, ncols + 1)
    @inbounds for p in 1:nnz
        c = col[p]
        t_ptr[c + 1] += Int32(1)
    end
    @inbounds for c in 1:ncols
        t_ptr[c + 1] += t_ptr[c]
    end
    t_ptr .+= Int32(1)
    cur = copy(t_ptr)
    t_col = Vector{Int32}(undef, nnz)
    t_val = Vector{Float64}(undef, nnz)
    @inbounds for r in 1:nrows
        for p in ptr[r]:(ptr[r + 1] - Int32(1))
            c = col[p]
            dest = cur[c]
            t_col[dest] = Int32(r)
            t_val[dest] = val[p]
            cur[c] = dest + Int32(1)
        end
    end
    return t_ptr, t_col, t_val
end

function sort_csr_rows!(n::Int, ptr::Vector{Int32}, col::Vector{Int32}, val::Vector{Float64})
    @inbounds for i in 1:n
        s = Int(ptr[i])
        e = Int(ptr[i + 1]) - 1
        for a in (s + 1):e
            ck = col[a]
            vk = val[a]
            b = a - 1
            while b >= s && col[b] > ck
                col[b + 1] = col[b]
                val[b + 1] = val[b]
                b -= 1
            end
            col[b + 1] = ck
            val[b + 1] = vk
        end
    end
    return nothing
end

function symmetrize_offdiag_csr(n::Int, ptr::Vector{Int32}, col::Vector{Int32}, val::Vector{Float64})
    sort_csr_rows!(n, ptr, col, val)
    t_ptr, t_col, t_val = transpose_csr(n, n, ptr, col, val)
    # t_col is already sorted because we iterated r = 1..n in transpose_csr
    new_ptr = Vector{Int32}(undef, n + 1)
    new_ptr[1] = Int32(1)
    # Count pass
    cnt_total = 0
    @inbounds for i in 1:n
        p1 = Int(ptr[i]); e1 = Int(ptr[i + 1]) - 1
        p2 = Int(t_ptr[i]); e2 = Int(t_ptr[i + 1]) - 1
        while p1 <= e1 || p2 <= e2
            if p2 > e2 || (p1 <= e1 && col[p1] < t_col[p2])
                p1 += 1
            elseif p1 > e1 || t_col[p2] < col[p1]
                p2 += 1
            else
                p1 += 1; p2 += 1
            end
            cnt_total += 1
        end
        new_ptr[i + 1] = Int32(cnt_total + 1)
    end
    new_col = Vector{Int32}(undef, cnt_total)
    new_val = Vector{Float64}(undef, cnt_total)
    pos = 1
    @inbounds for i in 1:n
        p1 = Int(ptr[i]); e1 = Int(ptr[i + 1]) - 1
        p2 = Int(t_ptr[i]); e2 = Int(t_ptr[i + 1]) - 1
        while p1 <= e1 || p2 <= e2
            if p2 > e2 || (p1 <= e1 && col[p1] < t_col[p2])
                new_col[pos] = col[p1]
                new_val[pos] = 0.5 * val[p1]
                p1 += 1
            elseif p1 > e1 || t_col[p2] < col[p1]
                new_col[pos] = t_col[p2]
                new_val[pos] = 0.5 * t_val[p2]
                p2 += 1
            else
                new_col[pos] = col[p1]
                new_val[pos] = 0.5 * (val[p1] + t_val[p2])
                p1 += 1; p2 += 1
            end
            pos += 1
        end
    end
    return new_ptr, new_col, new_val
end

function build_amg_level(
    rowptr::Vector{Int32},
    colval::Vector{Int32},
    nzval::Vector{Float64},
    diag::Vector{Float64},
    n::Int,
    tau::Float64
)
    # 1. Strength of connection S (-a_ij >= tau * max_{k!=i}(-a_ik))
    S_ptr = Vector{Int32}(undef, n + 1)
    S_ptr[1] = Int32(1)
    s_nnz = 0
    @inbounds for i in 1:n
        mval = 0.0
        for p in rowptr[i]:(rowptr[i + 1] - Int32(1))
            v = -nzval[p]
            if v > mval
                mval = v
            end
        end
        thr = tau * mval
        if thr > 0.0
            for p in rowptr[i]:(rowptr[i + 1] - Int32(1))
                if -nzval[p] >= thr
                    s_nnz += 1
                end
            end
        end
        S_ptr[i + 1] = Int32(s_nnz + 1)
    end

    S_col = Vector{Int32}(undef, s_nnz)
    S_val = Vector{Float64}(undef, s_nnz)
    pos = 1
    @inbounds for i in 1:n
        mval = 0.0
        for p in rowptr[i]:(rowptr[i + 1] - Int32(1))
            v = -nzval[p]
            if v > mval
                mval = v
            end
        end
        thr = tau * mval
        if thr > 0.0
            for p in rowptr[i]:(rowptr[i + 1] - Int32(1))
                v = -nzval[p]
                if v >= thr
                    S_col[pos] = colval[p]
                    S_val[pos] = v
                    pos += 1
                end
            end
        end
    end

    ST_ptr, ST_col, _ = transpose_csr(n, n, S_ptr, S_col, S_val)

    # 2. Ruge-Stuben Pass 1 (O(n) bucket queue)
    max_deg_st = 0
    @inbounds for i in 1:n
        d = Int(ST_ptr[i + 1] - ST_ptr[i])
        if d > max_deg_st
            max_deg_st = d
        end
    end
    max_lam = 2 * max_deg_st + 2
    head = zeros(Int32, max_lam + 2)
    prev = zeros(Int32, n)
    next = zeros(Int32, n)
    lam = zeros(Int32, n)
    status = zeros(Int8, n) # 0 = U, 1 = C, -1 = F

    top_lam = 0
    @inbounds for i in 1:n
        deg_s = Int(S_ptr[i + 1] - S_ptr[i])
        deg_st = Int(ST_ptr[i + 1] - ST_ptr[i])
        if deg_s == 0 && deg_st == 0
            status[i] = Int8(-1)
        else
            lam[i] = Int32(deg_st)
            if deg_st > top_lam
                top_lam = deg_st
            end
            bucket_insert!(head, prev, next, Int32(i), deg_st + 1)
        end
    end

    new_f_buf = Vector{Int32}(undef, max_deg_st + 1)
    @inbounds while top_lam >= 0
        b = top_lam + 1
        i = head[b]
        if i == 0
            top_lam -= 1
            continue
        end
        bucket_remove!(head, prev, next, i, b)
        status[i] = Int8(1)

        nf = 0
        for p in ST_ptr[i]:(ST_ptr[i + 1] - Int32(1))
            j = ST_col[p]
            if status[j] == Int8(0)
                bucket_remove!(head, prev, next, j, Int(lam[j]) + 1)
                status[j] = Int8(-1)
                nf += 1
                new_f_buf[nf] = j
            end
        end

        for idx in 1:nf
            j = new_f_buf[idx]
            for q in S_ptr[j]:(S_ptr[j + 1] - Int32(1))
                k = S_col[q]
                if status[k] == Int8(0)
                    lk = Int(lam[k])
                    bucket_remove!(head, prev, next, k, lk + 1)
                    lk_new = min(max_lam, lk + 1)
                    lam[k] = Int32(lk_new)
                    bucket_insert!(head, prev, next, k, lk_new + 1)
                    if lk_new > top_lam
                        top_lam = lk_new
                    end
                end
            end
        end

        for p in S_ptr[i]:(S_ptr[i + 1] - Int32(1))
            k = S_col[p]
            if status[k] == Int8(0)
                lk = Int(lam[k])
                bucket_remove!(head, prev, next, k, lk + 1)
                lk_new = max(0, lk - 1)
                lam[k] = Int32(lk_new)
                bucket_insert!(head, prev, next, k, lk_new + 1)
            end
        end
    end

    # 3. Ruge-Stuben Pass 2 (Algorithm A2: repair strong F-F pairs lacking shared C-point)
    c_mark = zeros(Int32, n)
    bad_f = Vector{Int32}(undef, n)
    @inbounds for i in 1:n
        if status[i] != Int8(-1)
            continue
        end
        sp_s = S_ptr[i]
        sp_e = S_ptr[i + 1] - Int32(1)
        if sp_s > sp_e
            continue
        end
        num_c = 0
        for p in sp_s:sp_e
            k = S_col[p]
            if status[k] == Int8(1)
                c_mark[k] = Int32(i)
                num_c += 1
            end
        end
        if num_c == 0
            status[i] = Int8(1)
            continue
        end
        nbad = 0
        for p in sp_s:sp_e
            m = S_col[p]
            if status[m] == Int8(-1)
                shared = false
                for q in S_ptr[m]:(S_ptr[m + 1] - Int32(1))
                    k = S_col[q]
                    if status[k] == Int8(1) && c_mark[k] == Int32(i)
                        shared = true
                        break
                    end
                end
                if !shared
                    nbad += 1
                    bad_f[nbad] = m
                end
            end
        end
        if nbad == 1
            status[bad_f[1]] = Int8(1)
        elseif nbad > 1
            m1 = bad_f[1]
            all_fixed = true
            for idx in 2:nbad
                m2 = bad_f[idx]
                has_m1 = false
                for q in S_ptr[m2]:(S_ptr[m2 + 1] - Int32(1))
                    if S_col[q] == m1
                        has_m1 = true
                        break
                    end
                end
                if !has_m1
                    all_fixed = false
                    break
                end
            end
            if all_fixed
                status[m1] = Int8(1)
            else
                status[i] = Int8(1)
            end
        end
    end

    nC = 0
    @inbounds for i in 1:n
        if status[i] == Int8(1)
            nC += 1
        end
    end
    nF = n - nC
    if nC == 0 || nC >= Int(floor(0.88 * n))
        return false, nC, Vector{Int32}(), AMGLevel(
            0, 0, 0, Float64[], Float64[],
            Int32[], Int32[], Float64[], Int32[], Int32[], Float64[],
            Int32[], Int32[], Float64[], Int32[], Int32[], Float64[]
        ), Int32[], Int32[], Float64[], Float64[]
    end

    # 4. CF permutation: 1..nC are C-points, (nC+1)..n are F-points
    perm = Vector{Int32}(undef, n)
    invperm = Vector{Int32}(undef, n)
    ci = Int32(0)
    fi = Int32(nC)
    @inbounds for i in 1:n
        if status[i] == Int8(1)
            ci += Int32(1)
            perm[i] = ci
            invperm[ci] = Int32(i)
        else
            fi += Int32(1)
            perm[i] = fi
            invperm[fi] = Int32(i)
        end
    end

    # 5. Build CF-permuted L (j < i), U (j > i), diag, dinv
    diag_cf = Vector{Float64}(undef, n)
    dinv_cf = Vector{Float64}(undef, n)
    L_ptr = Vector{Int32}(undef, n + 1)
    U_ptr = Vector{Int32}(undef, n + 1)
    L_ptr[1] = Int32(1)
    U_ptr[1] = Int32(1)
    l_nnz = 0
    u_nnz = 0
    @inbounds for i_new in 1:n
        i_old = invperm[i_new]
        d = diag[i_old]
        diag_cf[i_new] = d
        dinv_cf[i_new] = 1.0 / d
        for p in rowptr[i_old]:(rowptr[i_old + 1] - Int32(1))
            j_new = perm[colval[p]]
            if j_new < i_new
                l_nnz += 1
            elseif j_new > i_new
                u_nnz += 1
            end
        end
        L_ptr[i_new + 1] = Int32(l_nnz + 1)
        U_ptr[i_new + 1] = Int32(u_nnz + 1)
    end
    L_col = Vector{Int32}(undef, l_nnz)
    L_val = Vector{Float64}(undef, l_nnz)
    U_col = Vector{Int32}(undef, u_nnz)
    U_val = Vector{Float64}(undef, u_nnz)
    lp = 1
    up = 1
    @inbounds for i_new in 1:n
        i_old = invperm[i_new]
        for p in rowptr[i_old]:(rowptr[i_old + 1] - Int32(1))
            j_new = perm[colval[p]]
            v = nzval[p]
            if j_new < i_new
                L_col[lp] = j_new
                L_val[lp] = v
                lp += 1
            elseif j_new > i_new
                U_col[up] = j_new
                U_val[up] = v
                up += 1
            end
        end
    end
    sort_csr_rows!(n, L_ptr, L_col, L_val)
    sort_csr_rows!(n, U_ptr, U_col, U_val)

    # 6. Build Classical RS Interpolation W (nF x nC) with truncation
    w_mark = zeros(Int32, nC)
    w_acc = zeros(Float64, nC)
    c_list = Vector{Int32}(undef, nC)
    W_ptr = Vector{Int32}(undef, nF + 1)
    W_ptr[1] = Int32(1)
    W_col = Int32[]
    W_val = Float64[]
    sizehint!(W_col, 4 * nF)
    sizehint!(W_val, 4 * nF)

    @inbounds for f in 1:nF
        f_new = nC + f
        i_old = Int(invperm[f_new])
        sp_s = S_ptr[i_old]
        sp_e = S_ptr[i_old + 1] - Int32(1)
        if sp_s > sp_e
            W_ptr[f + 1] = Int32(length(W_col) + 1)
            continue
        end
        cnt = 0
        for p in sp_s:sp_e
            k = S_col[p]
            if status[k] == Int8(1)
                cid = perm[k]
                w_mark[cid] = Int32(f)
                w_acc[cid] = S_val[p]
                cnt += 1
                c_list[cnt] = cid
            end
        end
        for p in sp_s:sp_e
            m = S_col[p]
            if status[m] == Int8(-1)
                a_im = S_val[p]
                denom_m = 0.0
                for q in S_ptr[m]:(S_ptr[m + 1] - Int32(1))
                    k = S_col[q]
                    if status[k] == Int8(1) && w_mark[perm[k]] == Int32(f)
                        denom_m += S_val[q]
                    end
                end
                if denom_m > 0.0
                    sc = a_im / denom_m
                    for q in S_ptr[m]:(S_ptr[m + 1] - Int32(1))
                        k = S_col[q]
                        if status[k] == Int8(1) && w_mark[perm[k]] == Int32(f)
                            w_acc[perm[k]] += sc * S_val[q]
                        end
                    end
                end
            end
        end
        num_sum = 0.0
        for t in 1:cnt
            num_sum += w_acc[c_list[t]]
        end
        rsum = diag[i_old]
        for p in rowptr[i_old]:(rowptr[i_old + 1] - Int32(1))
            rsum += nzval[p]
        end
        d_eff = num_sum + max(0.0, rsum)
        if d_eff > 0.0 && cnt > 0
            orig_sum = num_sum / d_eff
            w_max = 0.0
            for t in 1:cnt
                cid = c_list[t]
                wt = w_acc[cid] / d_eff
                w_acc[cid] = wt
                if wt > w_max
                    w_max = wt
                end
            end
            w_thr = 0.05 * w_max
            kept_sum = 0.0
            for t in 1:cnt
                wt = w_acc[c_list[t]]
                if wt >= w_thr
                    kept_sum += wt
                end
            end
            rescale = kept_sum > 0.0 ? (orig_sum / kept_sum) : 1.0
            start_idx = length(W_col) + 1
            for t in 1:cnt
                cid = c_list[t]
                wt = w_acc[cid]
                if wt >= w_thr
                    push!(W_col, cid)
                    push!(W_val, wt * rescale)
                end
            end
            end_idx = length(W_col)
            # Insertion sort kept entries by column index
            for a in (start_idx + 1):end_idx
                ck = W_col[a]
                vk = W_val[a]
                b = a - 1
                while b >= start_idx && W_col[b] > ck
                    W_col[b + 1] = W_col[b]
                    W_val[b + 1] = W_val[b]
                    b -= 1
                end
                W_col[b + 1] = ck
                W_val[b + 1] = vk
            end
        end
        W_ptr[f + 1] = Int32(length(W_col) + 1)
    end

    WT_ptr, WT_col, WT_val = transpose_csr(nF, nC, W_ptr, W_col, W_val)

    # 7. Sparse Galerkin coarse operator Ac = P^T A P (in old indexing for A, P[i_old, :])
    P_ptr = Vector{Int32}(undef, n + 1)
    P_ptr[1] = Int32(1)
    p_nnz = nC + length(W_col)
    P_col = Vector{Int32}(undef, p_nnz)
    P_val = Vector{Float64}(undef, p_nnz)
    pp = 1
    @inbounds for i_old in 1:n
        idx_new = Int(perm[i_old])
        if idx_new <= nC
            P_col[pp] = Int32(idx_new)
            P_val[pp] = 1.0
            pp += 1
        else
            f = idx_new - nC
            for q in W_ptr[f]:(W_ptr[f + 1] - Int32(1))
                P_col[pp] = W_col[q]
                P_val[pp] = W_val[q]
                pp += 1
            end
        end
        P_ptr[i_old + 1] = Int32(pp)
    end
    PT_ptr, PT_col, PT_val = transpose_csr(n, nC, P_ptr, P_col, P_val)

    # Compute B = A * P (n x nC)
    spa_mark = zeros(Int32, nC)
    spa_val = zeros(Float64, nC)
    spa_cols = Vector{Int32}(undef, nC)
    B_ptr = Vector{Int32}(undef, n + 1)
    B_ptr[1] = Int32(1)
    B_col = Int32[]
    B_val = Float64[]
    sizehint!(B_col, 8 * n)
    sizehint!(B_val, 8 * n)

    @inbounds for i in 1:n
        scnt = 0
        di = diag[i]
        for q in P_ptr[i]:(P_ptr[i + 1] - Int32(1))
            J = P_col[q]
            spa_mark[J] = Int32(i)
            spa_val[J] = di * P_val[q]
            scnt += 1
            spa_cols[scnt] = J
        end
        for p in rowptr[i]:(rowptr[i + 1] - Int32(1))
            j = colval[p]
            aij = nzval[p]
            for q in P_ptr[j]:(P_ptr[j + 1] - Int32(1))
                J = P_col[q]
                if spa_mark[J] != Int32(i)
                    spa_mark[J] = Int32(i)
                    spa_val[J] = aij * P_val[q]
                    scnt += 1
                    spa_cols[scnt] = J
                else
                    spa_val[J] += aij * P_val[q]
                end
            end
        end
        for t in 1:scnt
            J = spa_cols[t]
            push!(B_col, J)
            push!(B_val, spa_val[J])
        end
        B_ptr[i + 1] = Int32(length(B_col) + 1)
    end

    # Compute Ac = PT * B (nC x nC)
    fill!(spa_mark, Int32(0))
    diag_c = zeros(Float64, nC)
    Ac_ptr = Vector{Int32}(undef, nC + 1)
    Ac_ptr[1] = Int32(1)
    Ac_col = Int32[]
    Ac_val = Float64[]
    sizehint!(Ac_col, 14 * nC)
    sizehint!(Ac_val, 14 * nC)

    @inbounds for I in 1:nC
        scnt = 0
        for p in PT_ptr[I]:(PT_ptr[I + 1] - Int32(1))
            i = PT_col[p]
            pti = PT_val[p]
            for q in B_ptr[i]:(B_ptr[i + 1] - Int32(1))
                J = B_col[q]
                if spa_mark[J] != Int32(I)
                    spa_mark[J] = Int32(I)
                    spa_val[J] = pti * B_val[q]
                    scnt += 1
                    spa_cols[scnt] = J
                else
                    spa_val[J] += pti * B_val[q]
                end
            end
        end
        for t in 1:scnt
            J = spa_cols[t]
            v = spa_val[J]
            if J == Int32(I)
                diag_c[I] = v
            elseif v != 0.0
                push!(Ac_col, J)
                push!(Ac_val, v)
            end
        end
        Ac_ptr[I + 1] = Int32(length(Ac_col) + 1)
    end

    Ac_ptr_sym, Ac_col_sym, Ac_val_sym = symmetrize_offdiag_csr(nC, Ac_ptr, Ac_col, Ac_val)

    lvl = AMGLevel(
        n, nC, nF, diag_cf, dinv_cf,
        L_ptr, L_col, L_val,
        U_ptr, U_col, U_val,
        W_ptr, W_col, W_val,
        WT_ptr, WT_col, WT_val
    )
    return true, nC, perm, lvl, Ac_ptr_sym, Ac_col_sym, Ac_val_sym, diag_c
end

function prepare(P)
    N = P.N
    n = P.n

    # 1. Red-Black indexing: Red = (i+j) even, Black = (i+j) odd
    f2b = zeros(Int32, N, N)
    f2r = zeros(Int32, N, N)
    nB = 0
    nR = 0
    @inbounds for j in 1:N
        for i in 1:N
            if ((i + j) & 1) == 1
                nB += 1
                f2b[i, j] = Int32(nB)
            else
                nR += 1
                f2r[i, j] = Int32(nR)
            end
        end
    end

    b2f_orig = Vector{Int32}(undef, nB)
    r2f = Vector{Int32}(undef, nR)
    b_i = Vector{Int32}(undef, nB)
    b_j = Vector{Int32}(undef, nB)
    r_i = Vector{Int32}(undef, nR)
    r_j = Vector{Int32}(undef, nR)
    dinv_red = Vector{Float64}(undef, nR)
    s_red = Vector{Float64}(undef, nR)
    s_black = Vector{Float64}(undef, nB)

    @inbounds for j in 1:N
        for i in 1:N
            idx = i + N * (j - 1)
            t_int = (i > 1 ? P.tw[i, j] : 0.0) +
                    (i < N ? P.te[i, j] : 0.0) +
                    (j > 1 ? P.ts[i, j] : 0.0) +
                    (j < N ? P.tn[i, j] : 0.0)
            s_cell = max(0.0, P.diag[idx] - t_int)
            if ((i + j) & 1) == 1
                bid = f2b[i, j]
                b2f_orig[bid] = Int32(idx)
                b_i[bid] = Int32(i)
                b_j[bid] = Int32(j)
                s_black[bid] = s_cell
            else
                rid = f2r[i, j]
                r2f[rid] = Int32(idx)
                r_i[rid] = Int32(i)
                r_j[rid] = Int32(j)
                dinv_red[rid] = 1.0 / P.diag[idx]
                s_red[rid] = s_cell
            end
        end
    end

    # 2. Assemble exact Black Schur complement S_B (at most 8 off-diagonals per node)
    sb_cnt = zeros(Int32, nB)
    sb_cols = zeros(Int32, 8, nB)
    sb_vals = zeros(Float64, 8, nB)
    sb_rsum = copy(s_black)

    nb_b = Vector{Int32}(undef, 4)
    nb_t = Vector{Float64}(undef, 4)
    @inbounds for r in 1:nR
        i = Int(r_i[r])
        j = Int(r_j[r])
        dr_inv = dinv_red[r]
        sr = s_red[r]
        m = 0
        if i > 1
            m += 1; nb_b[m] = f2b[i - 1, j]; nb_t[m] = P.tw[i, j]
        end
        if i < N
            m += 1; nb_b[m] = f2b[i + 1, j]; nb_t[m] = P.te[i, j]
        end
        if j > 1
            m += 1; nb_b[m] = f2b[i, j - 1]; nb_t[m] = P.ts[i, j]
        end
        if j < N
            m += 1; nb_b[m] = f2b[i, j + 1]; nb_t[m] = P.tn[i, j]
        end
        for p in 1:m
            bp = nb_b[p]
            tp = nb_t[p]
            sb_rsum[bp] += tp * dr_inv * sr
            for q in 1:m
                if p != q
                    bq = nb_b[q]
                    w = -tp * nb_t[q] * dr_inv
                    c = Int(sb_cnt[bp])
                    found = 0
                    for s in 1:c
                        if sb_cols[s, bp] == bq
                            found = s
                            break
                        end
                    end
                    if found > 0
                        sb_vals[found, bp] += w
                    else
                        c += 1
                        sb_cnt[bp] = Int32(c)
                        sb_cols[c, bp] = bq
                        sb_vals[c, bp] = w
                    end
                end
            end
        end
    end

    curr_ptr = Vector{Int32}(undef, nB + 1)
    curr_ptr[1] = Int32(1)
    tot_sb = 0
    @inbounds for b in 1:nB
        tot_sb += Int(sb_cnt[b])
        curr_ptr[b + 1] = Int32(tot_sb + 1)
    end
    curr_col = Vector{Int32}(undef, tot_sb)
    curr_val = Vector{Float64}(undef, tot_sb)
    curr_diag = Vector{Float64}(undef, nB)
    pos = 1
    @inbounds for b in 1:nB
        c = Int(sb_cnt[b])
        off_sum = 0.0
        for s in 1:c
            v = sb_vals[s, b]
            curr_col[pos] = sb_cols[s, b]
            curr_val[pos] = v
            off_sum += v
            pos += 1
        end
        curr_diag[b] = sb_rsum[b] - off_sum
    end
    curr
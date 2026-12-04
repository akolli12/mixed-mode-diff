# Helmholtz go/no-go (step 18): can Enzyme differentiate a complex-valued GMRES with a
# complex shifted-Laplacian preconditioner, written in plain loops the way LLM-written
# programs are? No LLM calls, no API keys. Run from the repo root (Julia 1.11 of the Manifest):
#
#   julia --project=julia julia/idea2/check_complex_enzyme.jl
#
# Setup, mirroring the diffusion harness: the system is the Helmholtz operator A x = b
# (MMDData.helmholtz_matrix, beta = 0, with PML); the loss is log10(‖b − A x_m‖/‖b‖) after
# m = 10 right-preconditioned GMRES steps from x = 0. The preconditioner is ν damped-Jacobi
# sweeps on the shifted Laplacian A_β = A − iβ diag(k²): θ = (β, ω), real, as the search's θ
# is. Enzyme's gradient is compared with central finite differences; the primal and gradient
# times are printed. Everything complex (matrix, vectors, Arnoldi, complex Givens rotations,
# back substitution) is written as loops over ComplexF64 arrays.
#
# PASS for every case = Enzyme handles complex arithmetic here; the Helmholtz harness can
# keep complex arrays. A failure (error or mismatch) means storing real and imaginary
# parts as separate Float64 arrays, which is more work for the harness and for the LLM.

using MMDData, Enzyme, SparseArrays, LinearAlgebra, Printf

const DATA = joinpath(@__DIR__, "..", "..", "data", "helmholtz")

struct HProb
    colptr::Vector{Int}
    rowval::Vector{Int}
    nzval::Vector{ComplexF64}     # A (β = 0), column-stored
    d0::Vector{ComplexF64}        # diag(A)
    k2::Vector{ComplexF64}        # shift direction: A_β = A − iβ diag(k2)
    b::Vector{ComplexF64}
end

function hprob(medium, freq, s)
    hs = load_helmholtz(joinpath(DATA, "helmholtz_$(medium)_train.h5"))
    A, b, c = helmholtz_instance(hs, freq, s; beta = 0.0)
    A1, _, _ = helmholtz_instance(hs, freq, s; beta = 1.0)
    d0 = Vector(diag(A))
    k2 = im .* (Vector(diag(A1)) .- d0)       # diag(A1) − diag(A0) = −i k2
    return HProb(copy(A.colptr), copy(A.rowval), copy(A.nzval), d0, k2, b)
end

"""y = A x (β = 0), scatter over columns."""
function amul!(y, P::HProb, x)
    fill!(y, zero(ComplexF64))
    @inbounds for j in 1:length(P.colptr)-1
        xj = x[j]
        for q in P.colptr[j]:(P.colptr[j+1]-1)
            y[P.rowval[q]] += P.nzval[q] * xj
        end
    end
    return nothing
end

"""z ≈ A_β⁻¹ r: ν damped-Jacobi sweeps from z = 0 (uses the work vector t)."""
function precond!(z, r, P::HProb, θ, ν, t)
    β, ω = θ[1], θ[2]
    n = length(r)
    fill!(z, zero(ComplexF64))
    for _ in 1:ν
        amul!(t, P, z)
        for i in 1:n
            dβ = P.d0[i] - im * β * P.k2[i]
            res = r[i] - (t[i] - im * β * P.k2[i] * z[i])
            z[i] += ω * res / dβ
        end
    end
    return nothing
end

function cnorm(x)
    s = 0.0
    for v in x
        s += abs2(v)
    end
    return sqrt(s)
end

"""log10(‖b − A x_m‖/‖b‖) after m right-preconditioned GMRES steps from x = 0."""
function gmres_loss(θ, P::HProb, m::Int, ν::Int)
    n = length(P.b)
    V = zeros(ComplexF64, n, m + 1)
    Z = zeros(ComplexF64, n, m)
    H = zeros(ComplexF64, m + 1, m)
    w = zeros(ComplexF64, n); z = zeros(ComplexF64, n); t = zeros(ComplexF64, n)
    vj = zeros(ComplexF64, n)
    cs = zeros(m); sn = zeros(ComplexF64, m); g = zeros(ComplexF64, m + 1)
    bn = cnorm(P.b)
    for i in 1:n
        V[i, 1] = P.b[i] / bn
    end
    g[1] = bn
    for j in 1:m
        for i in 1:n
            vj[i] = V[i, j]
        end
        precond!(z, vj, P, θ, ν, t)
        for i in 1:n
            Z[i, j] = z[i]
        end
        amul!(w, P, z)
        for l in 1:j                          # modified Gram–Schmidt
            h = zero(ComplexF64)
            for i in 1:n
                h += conj(V[i, l]) * w[i]
            end
            H[l, j] = h
            for i in 1:n
                w[i] -= h * V[i, l]
            end
        end
        hn = cnorm(w)
        H[j+1, j] = hn
        for i in 1:n
            V[i, j+1] = w[i] / hn
        end
        for l in 1:j-1                        # earlier Givens rotations
            a = H[l, j]; bb = H[l+1, j]
            H[l, j] = cs[l] * a + sn[l] * bb
            H[l+1, j] = -conj(sn[l]) * a + cs[l] * bb
        end
        a = H[j, j]; bb = H[j+1, j]           # new rotation zeroes H[j+1, j]
        ρ = sqrt(abs2(a) + abs2(bb))
        cs[j] = abs(a) / ρ
        sn[j] = (a / abs(a)) * conj(bb) / ρ
        H[j, j] = cs[j] * a + sn[j] * bb
        H[j+1, j] = zero(ComplexF64)
        g[j+1] = -conj(sn[j]) * g[j]
        g[j] = cs[j] * g[j]
    end
    y = zeros(ComplexF64, m)                  # back substitution
    for j in m:-1:1
        s = g[j]
        for l in j+1:m
            s -= H[j, l] * y[l]
        end
        y[j] = s / H[j, j]
    end
    x = zeros(ComplexF64, n)                  # x = Z y; loss from the true residual
    for j in 1:m, i in 1:n
        x[i] += Z[i, j] * y[j]
    end
    amul!(w, P, x)
    r2 = 0.0
    for i in 1:n
        r2 += abs2(P.b[i] - w[i])
    end
    return log10(sqrt(r2) / bn)
end

function check(medium, freq, θ; m = 10, ν = 3)
    P = hprob(medium, freq, 1)
    n = length(P.b)
    L = gmres_loss(θ, P, m, ν)
    tp = @elapsed gmres_loss(θ, P, m, ν)
    dθ = zeros(length(θ))
    ok_run = true
    tg = NaN
    try
        autodiff(set_runtime_activity(Reverse), gmres_loss, Active,
                 Duplicated(copy(θ), dθ), Const(P), Const(m), Const(ν))   # compile
        dθ .= 0
        tg = @elapsed autodiff(set_runtime_activity(Reverse), gmres_loss, Active,
                               Duplicated(copy(θ), dθ), Const(P), Const(m), Const(ν))
    catch err
        ok_run = false
        println("  Enzyme FAILED on $medium freq $freq: ", sprint(showerror, err)[1:min(end, 1500)])
    end
    fd = zeros(length(θ))
    for k in eachindex(θ)
        h = 1e-6 * max(1.0, abs(θ[k]))
        tp_ = copy(θ); tp_[k] += h
        tm_ = copy(θ); tm_[k] -= h
        fd[k] = (gmres_loss(tp_, P, m, ν) - gmres_loss(tm_, P, m, ν)) / 2h
    end
    relerr = ok_run ? norm(dθ .- fd) / max(norm(fd), 1e-12) : Inf     # relative to the gradient's size
    pass = ok_run && relerr < 1e-4
    @printf("%-10s freq %2d  n = %6d  θ = (β %.2f, ω %.2f)  loss %7.3f  Enzyme %s  FD %s  rel err %.1e  primal %.3f s  gradient %.3f s  %s\n",
            medium, freq, n, θ[1], θ[2], L, string(round.(dθ; sigdigits = 5)), string(round.(fd; sigdigits = 5)),
            relerr, tp, tg, pass ? "PASS" : "FAIL")
    return pass
end

println("Enzyme on complex GMRES + shifted-Laplacian Jacobi (m = 10, ν = 3); julia ", VERSION)
results = Bool[]
for (medium, freq) in (("constant", 2), ("constant", 8), ("inclusions", 8), ("layered", 16))
    for θ in ([0.5, 0.7], [1.0, 0.5])
        push!(results, check(medium, freq, θ))
    end
end
println(all(results) ? "\nALL PASS: complex arithmetic works under Enzyme for this setup." :
                       "\nSOME FAILED: see above (error text or Enzyme vs FD mismatch).")

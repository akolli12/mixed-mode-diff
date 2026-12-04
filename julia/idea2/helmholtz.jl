# Idea 2, Helmholtz family (step 18): problems and the fixed GMRES around a candidate
# preconditioner. Included by harness.jl; the diffusion path does not use anything here.
#
# Problem: -Δu - (ω/c(x))² u = f on the unit square inside a PML, discretised on a node grid
# with a fixed number of points per wavelength (python/helmholtz.py, MMDData.helmholtz_matrix),
# so the grid grows with the frequency. A is complex symmetric (A = Aᵀ, not Hermitian) and
# indefinite. Families are "helmholtz_<medium>" (constant, layered, smooth, inclusions); the
# "level" of a problem is its frequency in wavelengths across the domain (2, 4, 8, 16, 32).
#
# Only the "precond" frame: the candidate writes z = M⁻¹ r (complex vectors) and a fixed
# flexible GMRES applies it (right preconditioning, so M may change between calls).
#   loss:        log10(‖b − A x_m‖/‖b‖) after m GMRES steps from x = 0 (no restart)
#   iterations:  restarted flexible GMRES(GMRES_RESTART) to ‖r‖/‖b‖ ≤ TOL
#   work:        as for diffusion, plus GMRES's own orthogonalisation: step j of a cycle
#                orthogonalises against j vectors (j dot products and j updates, 2j·n complex
#                multiply-adds), counted as 2j·n/nnz(A) matvecs. The same for every method.

const GMRES_RESTART = 30

# LinearAlgebra's norm (BLAS dznrm2) returned NaN for some complex right-hand sides on an Apple
# M-series Mac (check 2026-12-02: 5 of 8 instances at 16 wavelengths, all entries finite), so
# the Helmholtz code uses its own loops for norms and inner products of complex vectors.
"""‖x‖₂ as a loop."""
function cnorm(x)
    s = 0.0
    @inbounds for v in x
        s += abs2(v)
    end
    return sqrt(s)
end
"""xᴴ y as a loop."""
function cdot(x, y)
    s = zero(ComplexF64)
    @inbounds for i in eachindex(x)
        s += conj(x[i]) * y[i]
    end
    return s
end

"""One Helmholtz system A x = b, in the form candidates see."""
struct HelmholtzProblem
    medium::String
    freq::Float64                # wavelengths across the domain at c = 1 (the level)
    omega::Float64               # angular frequency 2π freq
    N::Int                       # cells per side of the physical square (h = 1/N)
    npml::Int                    # PML nodes on each side
    nt::Int                      # nodes per side incl. the PML; unknown (i, j) is i + nt*(j-1)
    n::Int                       # number of unknowns, nt^2
    h::Float64
    c::Matrix{Float64}           # sound speed on the full grid (nt x nt)
    A::SparseMatrixCSC{ComplexF64,Int}   # the Helmholtz matrix (5-point, complex symmetric)
    diag::Vector{ComplexF64}
    k2::Vector{ComplexF64}       # diagonal of the k² term: A = L - diag(k2); the shifted Laplacian
                                 # with k² → (α + iβ) k² is A + ((1 - α) - iβ) diag(k2)
    b::Vector{ComplexF64}
end

level(P::HelmholtzProblem) = P.freq

function make_helmholtz(medium, hs, freq, s)
    g = hs[freq]
    A, b, c = helmholtz_instance(hs, freq, s; beta = 0.0)
    A1, _, _ = helmholtz_instance(hs, freq, s; beta = 1.0)
    d0 = Vector(diag(A))
    k2 = im .* (Vector(diag(A1)) .- d0)          # diag(A at β = 1) − diag(A) = −i k2
    nt = size(c, 1)
    return HelmholtzProblem(medium, Float64(freq), 2π * freq, g.N, g.npml, nt, nt^2, 1.0 / g.N,
                            Matrix{Float64}(c), A, d0, k2, ComplexF64.(b))
end

helmholtz_dir(datadir) = joinpath(datadir, "..", "helmholtz")
medium_of(family) = family[length("helmholtz_")+1:end]

function load_helmholtz_problems(datadir, family, split, instances, levels)
    med = medium_of(family)
    hs = load_helmholtz(joinpath(helmholtz_dir(datadir), "helmholtz_$(med)_$(split).h5"))
    return [make_helmholtz(med, hs, Int(lv), s) for lv in levels for s in instances]
end

function helmholtz_levels(datadir, family)
    hs = load_helmholtz(joinpath(helmholtz_dir(datadir), "helmholtz_$(medium_of(family))_train.h5"))
    return sort(Float64.(collect(keys(hs))))
end

"""y = A x for the Helmholtz matrix, written with loops so Enzyme differentiates it."""
function matvec!(y::AbstractVector, P::HelmholtzProblem, x::AbstractVector)
    fill!(y, 0)
    colptr, rowval, nzval = P.A.colptr, P.A.rowval, P.A.nzval
    @inbounds for j in 1:P.n
        xj = x[j]
        for q in colptr[j]:(colptr[j+1]-1)
            y[rowval[q]] += nzval[q] * xj
        end
    end
    return y
end

"""Complex Givens rotation (c real, s complex) that zeroes b in (a, b)."""
@inline function givens(a::ComplexF64, b::ComplexF64)
    ρ = sqrt(abs2(a) + abs2(b))
    abs(a) == 0 && return (0.0, one(ComplexF64), b)
    c = abs(a) / ρ
    s = (a / abs(a)) * conj(b) / ρ
    return (c, s, c * a + s * b)
end

"""Relative residual ‖b − A x_m‖/‖b‖ after m flexible-GMRES steps from x = 0 (training loss)."""
function run_precond(setup_f, precond_f, P::HelmholtzProblem, C, θ, m::Int)
    S = setup_f(P, C, θ)
    n = P.n
    V = zeros(ComplexF64, n, m + 1); Z = zeros(ComplexF64, n, m); H = zeros(ComplexF64, m + 1, m)
    w = zeros(ComplexF64, n); z = zeros(ComplexF64, n); vj = zeros(ComplexF64, n)
    cs = zeros(m); sn = zeros(ComplexF64, m); g = zeros(ComplexF64, m + 1)
    bn2 = 0.0
    for i in 1:n
        bn2 += abs2(P.b[i])
    end
    bn = sqrt(bn2)
    for i in 1:n
        V[i, 1] = P.b[i] / bn
    end
    g[1] = bn
    for j in 1:m
        for i in 1:n
            vj[i] = V[i, j]
        end
        precond_f(z, vj, P, S, θ)
        for i in 1:n
            Z[i, j] = z[i]
        end
        matvec!(w, P, z)
        for l in 1:j                              # modified Gram–Schmidt
            h = zero(ComplexF64)
            for i in 1:n
                h += conj(V[i, l]) * w[i]
            end
            H[l, j] = h
            for i in 1:n
                w[i] -= h * V[i, l]
            end
        end
        hn2 = 0.0                                 # ‖w‖ as a loop (no BLAS call on an active vector)
        for i in 1:n
            hn2 += abs2(w[i])
        end
        hn = sqrt(hn2)
        H[j+1, j] = hn
        for i in 1:n
            V[i, j+1] = w[i] / hn
        end
        for l in 1:j-1
            a = H[l, j]; bb = H[l+1, j]
            H[l, j] = cs[l] * a + sn[l] * bb
            H[l+1, j] = -conj(sn[l]) * a + cs[l] * bb
        end
        cs[j], sn[j], H[j, j] = givens(H[j, j], H[j+1, j])
        H[j+1, j] = zero(ComplexF64)
        g[j+1] = -conj(sn[j]) * g[j]
        g[j] = cs[j] * g[j]
    end
    y = zeros(ComplexF64, m)
    for j in m:-1:1
        s = g[j]
        for l in j+1:m
            s -= H[j, l] * y[l]
        end
        y[j] = s / H[j, j]
    end
    x = zeros(ComplexF64, n)
    for j in 1:m, i in 1:n
        x[i] += Z[i, j] * y[j]
    end
    matvec!(w, P, x)
    r2 = 0.0
    for i in 1:n
        r2 += abs2(P.b[i] - w[i])
    end
    return sqrt(r2) / bn
end

run_solver(init_f, step_f, P::HelmholtzProblem, C, θ, m::Int) =
    error("Helmholtz problems support only the \"precond\" frame (a fixed GMRES around your preconditioner)")
iterations_solver(init_f, step_f, P::HelmholtzProblem, C, θ, maxit) =
    error("Helmholtz problems support only the \"precond\" frame (a fixed GMRES around your preconditioner)")

"""(iterations to ‖r‖/‖b‖ ≤ TOL or maxit + 1, relative residual at the end) with restarted
flexible GMRES(GMRES_RESTART) from x = 0. A breakdown returns (maxit + 1, Inf)."""
function iterations_precond(setup_f, precond_f, P::HelmholtzProblem, C, θ, maxit)
    S = setup_f(P, C, θ)
    n, R = P.n, GMRES_RESTART
    x = zeros(ComplexF64, n); r = copy(P.b); Ax = zeros(ComplexF64, n)
    V = zeros(ComplexF64, n, R + 1); Z = zeros(ComplexF64, n, R); H = zeros(ComplexF64, R + 1, R)
    cs = zeros(R); sn = zeros(ComplexF64, R); g = zeros(ComplexF64, R + 1); y = zeros(ComplexF64, R)
    w = zeros(ComplexF64, n); z = zeros(ComplexF64, n); vj = zeros(ComplexF64, n)
    bn = cnorm(P.b)
    its = 0
    res = 1.0
    while true
        β0 = cnorm(r)
        res = β0 / bn
        isfinite(res) || return (maxit + 1, Inf)
        res <= TOL && return (its, res)
        its >= maxit && return (maxit + 1, res)
        @views V[:, 1] .= r ./ β0
        fill!(g, 0); g[1] = β0
        k = 0
        for j in 1:R
            its += 1; k = j
            @views vj .= V[:, j]
            precond_f(z, vj, P, S, θ)
            @views Z[:, j] .= z
            matvec!(w, P, z)
            for l in 1:j
                h = @views cdot(V[:, l], w)       # conj(V[:, l])ᵀ w
                H[l, j] = h
                @views w .-= h .* V[:, l]
            end
            hn = cnorm(w)
            H[j+1, j] = hn
            hn > 0 && (@views V[:, j+1] .= w ./ hn)
            for l in 1:j-1
                a = H[l, j]; bb = H[l+1, j]
                H[l, j] = cs[l] * a + sn[l] * bb
                H[l+1, j] = -conj(sn[l]) * a + cs[l] * bb
            end
            cs[j], sn[j], H[j, j] = givens(H[j, j], H[j+1, j])
            H[j+1, j] = 0
            g[j+1] = -conj(sn[j]) * g[j]
            g[j] = cs[j] * g[j]
            est = abs(g[j+1]) / bn
            isfinite(est) || return (maxit + 1, Inf)
            (est <= TOL || its >= maxit || hn == 0) && break
        end
        for j in k:-1:1                           # y = H[1:k, 1:k] \ g[1:k]
            s = g[j]
            for l in j+1:k
                s -= H[j, l] * y[l]
            end
            y[j] = s / H[j, j]
        end
        for j in 1:k
            @views x .+= y[j] .* Z[:, j]
        end
        matvec!(Ax, P, x)
        r .= P.b .- Ax
    end
end

"""GMRES orthogonalisation work for `e` (effective, possibly fractional) iterations with
restarts every GMRES_RESTART, in matvec equivalents: step j of a cycle costs 2j·n/nnz(A)."""
function iteration_overhead(P::HelmholtzProblem, e)
    R = GMRES_RESTART
    full = floor(e / R)
    rem = e - full * R
    steps = full * R * (R + 1) / 2 + rem * (rem + 1) / 2
    return steps * 2 * P.n / nnz(P.A)
end

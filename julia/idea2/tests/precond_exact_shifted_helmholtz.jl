# Test program (check_helmholtz.jl, helmholtz_baselines.jl): the exact shifted-Laplacian
# preconditioner M = A - 0.5i diag(k2), i.e. k² → (1 + 0.5i) k², factorised once by a sparse
# LU in prepare (not allowed for LLM programs, which may not use SparseArrays: a baseline).
# θ only scales the result, which does not change GMRES; it is not tuned.
using SparseArrays
const THETA0 = [1.0]
const LOWER = [1.0]
const UPPER = [1.0]
const THETA_NAMES = ["scale"]
prepare(P) = lu(P.A - 0.5im * spdiagm(0 => P.k2))
setup(P, C, θ) = C
function precond!(z, r, P, S, θ)
    ldiv!(z, S, r)
    z .*= θ[1]
    return nothing
end

# Test program (check_helmholtz.jl): the exact inverse of A itself (sparse LU in prepare), so
# GMRES must converge in one iteration. Checks the GMRES code, not a method.
using SparseArrays
const THETA0 = [1.0]
const LOWER = [1.0]
const UPPER = [1.0]
const THETA_NAMES = ["scale"]
prepare(P) = lu(P.A)
setup(P, C, θ) = C
function precond!(z, r, P, S, θ)
    ldiv!(z, S, r)
    return nothing
end

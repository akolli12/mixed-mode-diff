# Test program (check_helmholtz.jl): no preconditioning, z = θ[1] r (the scale does not change GMRES).
const THETA0 = [1.0]
const LOWER = [0.5]
const UPPER = [2.0]
const THETA_NAMES = ["scale"]
setup(P, θ) = nothing
function precond!(z, r, P, S, θ)
    z .= θ[1] .* r
    return nothing
end

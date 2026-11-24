"""
Validate and unpack `[α, β⊥, β_z]`.
"""
@inline function _unpack_3aniso(θ::Vector{Float64})
    length(θ) == 3 || throw(ArgumentError(
        "Opt3D_3Aniso requires θ = [α, β⊥, β_z]",
    ))
    θ[1] > 0.0 || throw(DomainError(θ[1], "α must be positive"))
    return θ[1], θ[2], θ[3]
end

function _hard_sphere_BC_3aniso!(θ::Vector{Float64}, params::Parameters)
    α, _, _ = _unpack_3aniso(θ)
    return _hard_sphere_BC_radial_aniso!(α, params)
end

function ν_contact_condition!(opt::Opt3D_3Aniso)
    opt.ν = _hard_sphere_BC_3aniso!(opt.θ, opt.params)
end

function log_ψ_sq(X::Matrix{Float64}, opt::Opt3D_3Aniso)
    α, βperp, βz = _unpack_3aniso(opt.θ)
    return _log_ψ_sq_radial_aniso(
        X, α, βperp, βperp, βz, opt,
    )
end

function log_grad_ψ(X::Matrix{Float64}, opt::Opt3D_3Aniso)
    α, _, _ = _unpack_3aniso(opt.θ)
    grad_α, grad_βx, grad_βy, grad_βz =
        _log_grad_ψ_radial_aniso(X, α, opt)
    return [grad_α, grad_βx + grad_βy, grad_βz]
end

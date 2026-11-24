"""
Validate and unpack `[α, β_x, β_y, β_z]`.
"""
@inline function _unpack_4aniso(θ::Vector{Float64})
    length(θ) == 4 || throw(ArgumentError(
        "Opt3D_4Aniso requires θ = [α, β_x, β_y, β_z]",
    ))
    θ[1] > 0.0 || throw(DomainError(θ[1], "α must be positive"))
    return θ[1], θ[2], θ[3], θ[4]
end

@inline _z_4aniso(r2::Float64, α::Float64, a_0::Float64) = α^2 * r2 / a_0^2

"""
Return the ν for which the Tricomi factor vanishes on the sphere `|r| = a_s`. Also store it as the
next `ν_guess`, and set the contact values `cut_r` and `U1_z_s`.
"""
function _hard_sphere_BC_radial_aniso!(α::Float64, params::Parameters)
    a_0 = params.system.a_0
    a_s = params.system.a_s
    z_s = _z_4aniso(a_s^2, α, a_0)

    hs_eq(ν) = U(-ν, 3/2, z_s)
    ν = find_zero(hs_eq, params.optim.ν_guess, Roots.Order0(); maxevals=10000)
    params.optim.ν_guess = ν

    params.interp.cut_r = sqrt(z_s)
    params.aux.U1_z_s = U(-ν + 1, 3/2 + 1, z_s)
    return ν
end

function _hard_sphere_BC_4aniso!(θ::Vector{Float64}, params::Parameters)
    α, _, _, _ = _unpack_4aniso(θ)
    return _hard_sphere_BC_radial_aniso!(α, params)
end

function ν_contact_condition!(opt::Opt3D_4Aniso)
    opt.ν = _hard_sphere_BC_4aniso!(opt.θ, opt.params)
end

function _log_ψ_sq_radial_aniso(X::Matrix{Float64}, α::Float64,
                                    βx::Float64, βy::Float64, βz::Float64,
                                    opt::Opt3D_Aniso)
    params = opt.params
    U_itp = opt.U_itp

    N = params.system.N
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    ax, ay, az = params.system.ax, params.system.ay, params.system.az

    Rx, Ry, Rz = 0.0, 0.0, 0.0
    @inbounds for i in 1:N
        Rx += X[1, i]
        Ry += X[2, i]
        Rz += X[3, i]
    end
    Rx /= N
    Ry /= N
    Rz /= N
    # Exact CM ground state: m ω_n/ħ = 2/a_n², since a_n is defined with the reduced mass μ = m/2
    log_ψ_CM_sq = -2N * (Rx^2/ax^2 + Ry^2/ay^2 + Rz^2/az^2)

    log_ψ_J_sq = 0.0
    @inbounds for i in 1:N-1, j in i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]
        r2 = rx^2 + ry^2 + rz^2

        # The Tricomi factor is radial in physical coordinates
        r2_eval = max(r2, cutoff^2)
        r2_scaled = r2_eval/a_0^2
        z_sqrt = abs(α) * sqrt(r2_scaled)
        log_U_sq = 2.0 * log(abs(U_itp.U0(z_sqrt)))

        decay = βx*rx^2/ax^2 + βy*ry^2/ay^2 + βz*rz^2/az^2
        log_ψ_J_sq += log_U_sq - decay
    end

    return log_ψ_CM_sq + log_ψ_J_sq
end

function log_ψ_sq(X::Matrix{Float64}, opt::Opt3D_4Aniso)
    α, βx, βy, βz = _unpack_4aniso(opt.θ)
    return _log_ψ_sq_radial_aniso(X, α, βx, βy, βz, opt)
end

function _log_grad_ψ_radial_aniso(X::Matrix{Float64}, α::Float64,
                                opt::Opt3D_Aniso)
    ν = opt.ν
    U_itp = opt.U_itp
    params = opt.params

    N = params.system.N
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    a_s = params.system.a_s
    ax, ay, az = params.system.ax, params.system.ay, params.system.az
    h = 1e-8

    z_s = _z_4aniso(a_s^2, α, a_0)
    U1_zs = params.aux.U1_z_s
    Ua_zs = imag(U(-ν + 1im*h, 3/2, z_s)) / h
    iszero(Ua_zs) && throw(DomainError(Ua_zs, "zero contact derivative with respect to Tricomi's first parameter"))

    # Implicit contribution through ν(α), with Ua = ∂U/∂(-ν)
    contact_coefficient = -2.0 * ν * α * a_s^2/a_0^2 * U1_zs/Ua_zs

    grad_α = 0.0
    grad_βx = 0.0
    grad_βy = 0.0
    grad_βz = 0.0

    @inbounds for i in 1:N-1, j in i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]
        r2 = rx^2 + ry^2 + rz^2
        r2_eval = max(r2, cutoff^2)
        r2_scaled = r2_eval/a_0^2
        z_sqrt = abs(α) * sqrt(r2_scaled)

        u0 = U_itp.U0(z_sqrt)
        u1 = U_itp.U1(z_sqrt)
        ua = U_itp.Uim(z_sqrt) / h

        grad_α += contact_coefficient * ua/u0 +
                  2.0 * ν * α * r2_scaled * u1/u0
        grad_βx -= 0.5 * rx^2/ax^2
        grad_βy -= 0.5 * ry^2/ay^2
        grad_βz -= 0.5 * rz^2/az^2
    end

    return grad_α, grad_βx, grad_βy, grad_βz
end

function log_grad_ψ(X::Matrix{Float64}, opt::Opt3D_4Aniso)
    α, _, _, _ = _unpack_4aniso(opt.θ)
    return collect(_log_grad_ψ_radial_aniso(X, α, opt))
end

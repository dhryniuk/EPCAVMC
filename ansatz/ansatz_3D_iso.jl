"""
Return the ν for which the Tricomi factor vanishes at the hard-sphere contact `r = a_s`. Also store
it as the next `ν_guess`, and set the contact values `cut_r` and `U1_z_s`.
"""
function _hard_sphere_BC!(θ::Vector{Float64}, params::Parameters)
    a_0 = params.system.a_0
    a_s = params.system.a_s

    hs_eq(ν) = U(-ν, 3/2, θ[1]^2 * a_s^2 / a_0^2)

    ν = find_zero(hs_eq, params.optim.ν_guess, Roots.Order0(); maxevals=10000)

    params.optim.ν_guess = ν
    
    params.interp.cut_r  = sqrt( θ[1]^2 * a_s^2 / a_0^2 )

    z_s = θ[1]^2 * a_s^2 / a_0^2
    params.aux.U1_z_s  = U(-ν+1, 3/2+1, z_s)

    return ν
end

function ν_contact_condition!(opt::Opt3D_Iso)
    opt.ν = _hard_sphere_BC!(opt.θ, opt.params)
end

function log_ψ_sq(X::Matrix{Float64}, opt::Opt3D_Iso)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    α, β = θ
    N = params.system.N
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0

    log_ψ_CM_sq::Float64 = 0.0
    R = zeros(Float64, 3)

    @inbounds @fastmath for i in 1:N
        @views R .+= X[:, i]
    end
    R .= R ./ N

    # Exact CM ground state, |ψ_CM|² = exp(-N mω|R|²/ħ) with m = 2μ
    μ, ω, ħ = params.system.μ, params.system.ω, params.system.ħ
    log_ψ_CM_sq = -N * (2μ*ω/ħ) * dot(R, R)

    log_ψ_J_sq = 0.0
    @inbounds @fastmath for i in 1:N, j in i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]

        r2 = rx*rx + ry*ry + rz*rz
        r̃2_clamped = max(r2, cutoff^2)/a_0^2

        z_sqrt = α*sqrt(r̃2_clamped)

        U_val_sq = U_itp.U0(z_sqrt)^2
        log_U = log(U_val_sq)
        log_ψ_J_sq += log_U - β * r̃2_clamped
    end

    return log_ψ_CM_sq + log_ψ_J_sq
end

"""
Reference version of `log_ψ_sq(X, opt)` with `U` evaluated exactly; not used by the sampler.
"""
function log_ψ_sq(X::Matrix{Float64}, opt::Opt3D_Iso, ν::Float64)
    θ = opt.θ; params = opt.params

    α, β = θ
    N = params.system.N
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    a_s = params.system.a_s

    log_ψ_CM_sq::Float64 = 0.0
    R = zeros(Float64, 3)

    @inbounds @fastmath for i in 1:N
        @views R .+= X[:, i]
    end
    R .= R ./ N

    # Exact CM ground state, |ψ_CM|² = exp(-N mω|R|²/ħ) with m = 2μ
    μ, ω, ħ = params.system.μ, params.system.ω, params.system.ħ
    log_ψ_CM_sq = -N * (2μ*ω/ħ) * dot(R, R)

    log_ψ_J_sq = 0.0
    @inbounds @fastmath for i in 1:N, j in i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]

        r2 = rx*rx + ry*ry + rz*rz
        r2_clamped = max(r2, cutoff^2)

        a = -ν
        b = 3/2
        z = α^2 * r2_clamped / a_0^2
        
        U0 = r2 <= a_s^2 ? 0.0 : U(a, b, z)
        U_val_sq = U0^2
        log_ψ_J_sq += log(U_val_sq) - β / a_0^2 * r2_clamped
    end

    return log_ψ_CM_sq + log_ψ_J_sq
end

function log_grad_ψ(X::Matrix{Float64}, opt::Opt3D_Iso)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    α, β = θ
    a_0 = params.system.a_0
    a_s = params.system.a_s
    cutoff = params.interp.cutoff

    grad_α = 0.0
    grad_β = 0.0
    N = params.system.N

    h = 1e-8

    # ν depends on α through the hard-sphere condition U(-ν, 3/2, α²a_s²/a_0²) = 0, so
    # d(-ν)/dα = -2να a_s²/a_0² U1(z_s) / ∂U/∂(-ν)(z_s), with ∂U/∂(-ν) taken at the contact point
    z_s = α^2 * a_s^2 / a_0^2
    Ua_zs = imag(U(-ν + 1im*h, 3/2, z_s)) / h
    contact_coefficient = -2 * ν * α * a_s^2 / a_0^2 * params.aux.U1_z_s / Ua_zs

    @inbounds @fastmath for i in 1:N, j in i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]

        r2  = rx^2 + ry^2 + rz^2
        r̃2_clamped = max(r2, cutoff^2)/a_0^2

        z_sqrt = α * sqrt(r̃2_clamped)

        # ∂/∂α U(-ν, 3/2, α²·r̃²):  dz/dα = 2α·r̃², dU/dz = ν·U1
        dα_U = 2 * ν * α * r̃2_clamped * U_itp.U1(z_sqrt)

        # ∂/∂α through ν(α): ∂U/∂(-ν) at the pair distance times d(-ν)/dα
        dν_U = contact_coefficient * U_itp.Uim(z_sqrt) / h

        u   = U_itp.U0(z_sqrt)
        Δ   = (dα_U + dν_U) / u

        grad_α += Δ
        grad_β += -r̃2_clamped / 2   
    end

    return [grad_α, grad_β]
end

"""
Reference version of `log_grad_ψ(X, opt)` with `U` evaluated exactly; not used by the optimiser.
"""
function log_grad_ψ(X::Matrix{Float64}, opt::Opt3D_Iso, ν::Float64)
    θ = opt.θ; params = opt.params

    α, β = θ
    a_0 = params.system.a_0
    a_s = params.system.a_s
    cutoff = params.interp.cutoff

    grad_α = 0.0
    grad_β = 0.0
    N = params.system.N

    ε_reg = eps()

    h = 1e-8
    a = -ν
    b = 3/2

    # d(-ν)/dα from the hard-sphere condition, with ∂U/∂(-ν) taken at the contact point
    z_s = α^2 * a_s^2 / a_0^2 + ε_reg
    contact_coefficient = -2 * ν * α * a_s^2 / a_0^2 * U(a+1, b+1, z_s) / (imag(U(a + 1im*h, b, z_s)) / h)

    @fastmath @inbounds for i in 1:N, j in i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]

        r2 = rx*rx + ry*ry + rz*rz
        r2_clamped = max(r2, cutoff^2)

        z = α^2 * r2_clamped / a_0^2
        dα_U = 2 * ν * α * r2_clamped / a_0^2 * U(a+1, b+1, z)

        dν_U = contact_coefficient * imag(U(a + 1im*h, b, z)) / h
        Δ = (dα_U + dν_U) / U(a, b, z)

        grad_α += Δ
        grad_β += -r2_clamped / (2 * a_0^2)
    end
    return [grad_α, grad_β]
end

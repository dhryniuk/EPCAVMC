"""
Return the ν that satisfies the 1D contact condition `α Γ(1/2-ν)/Γ(-ν) = -g/(2ħω a_0)`.
"""
function _Busch_1D(θ::Vector{Float64}, params::Parameters)
    g = params.system.g
    ħ = params.system.ħ
    ω = params.system.ω
    a_0 = params.system.a_0
    
    busch_eq(ν) = θ[1] * gamma(1/2 - ν)/gamma(-ν) + g/(2*ħ*ω*a_0)
    ν = 0.0
    if g>0
        ν = find_zero(busch_eq, (0.0, 0.5))
    else
        ν = find_zero(busch_eq, params.optim.ν_guess)
    end
    return ν
end

"""
Set `opt.ν` from the contact condition for the current θ: the Busch condition in 1D, the hard-sphere
node in 3D (which also updates the contact values in `opt.params`).
"""
function ν_contact_condition!(opt::Opt1D)
    opt.ν = _Busch_1D(opt.θ, opt.params)
end

"""
Reference version of `log_ψ_sq(X, opt)` with `U` evaluated exactly; not used by the sampler.
"""
function log_ψ_sq(X::Vector{Float64}, ν::Float64, opt::Opt1D)
    θ = opt.θ; params = opt.params

    α, β = θ
    N = length(X)
    a_0 = params.system.a_0
    cutoff = params.interp.cutoff

    R = sum(X) / N
    # Exact CM ground state, |ψ_CM|² = exp(-N mωR²/ħ) with m = 2μ
    μ, ω, ħ = params.system.μ, params.system.ω, params.system.ħ
    log_ψ_CM = -N * (2μ*ω/ħ) * R^2
    
    log_ψ_J_sq = 0.0
    @fastmath @inbounds for i in 1:N, j in i+1:N
        r_raw = (X[i] - X[j])
        r_mag = max(abs(r_raw), cutoff)
        r2 = r_mag^2

        a = -ν
        b = 1/2
        z = α^2 * r2 / a_0^2
        U_val_sq = U(a, b, z)^2
        log_ψ_J_sq += log(U_val_sq) - (β/a_0^2)*r2
    end
    return log_ψ_CM + log_ψ_J_sq
end

"""
Return log|ψ(X)|², unnormalised, for the positions `X` (N values in 1D, 3 × N in 3D).
"""
function log_ψ_sq(X::Vector{Float64}, opt::Opt1D)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    α, β = θ
    N = length(X)
    a_0 = params.system.a_0
    cutoff = params.interp.cutoff

    R = sum(X) / N
    # Exact CM ground state, |ψ_CM|² = exp(-N mωR²/ħ) with m = 2μ
    μ, ω, ħ = params.system.μ, params.system.ω, params.system.ħ
    log_ψ_CM = -N * (2μ*ω/ħ) * R^2
    
    log_ψ_J_sq = 0.0
    @inbounds @fastmath for i in 1:N, j in i+1:N
        r_raw = (X[i] - X[j])
        r_mag = max(abs(r_raw), cutoff) + eps()
        r2 = r_mag^2

        z_sqrt = α * r_mag / a_0
        U_val_sq = U_itp.U0(z_sqrt)^2
        log_ψ_J_sq += log(U_val_sq) - (β/a_0^2)*r2
    end
    return log_ψ_CM + log_ψ_J_sq
end

"""
Reference version of `log_grad_ψ(X, opt)` with `U` evaluated exactly; not used by the optimiser.
"""
function log_grad_ψ(X::Vector{Float64}, ν::Float64, opt::Opt1D)
    θ = opt.θ; params = opt.params

    α, β = θ
    a_0 = params.system.a_0
    cutoff = params.interp.cutoff

    grad_α = 0.0
    grad_β = 0.0
    N = length(X)
    h = 1e-8
    @inbounds @fastmath for i in 1:N, j in i+1:N
        r_raw = (X[i] - X[j])
        r_mag = max(abs(r_raw), cutoff)
        r2 = r_mag^2

        z = α^2*r2/a_0^2

        dα_U = 2*ν * α * r2/a_0^2 * U(-ν + 1, 3/2, z)
        dν_U = -imag( U(-ν + 1im*h, 1/2, z) ) / (h * α * (digamma(1/2 - ν) - digamma(-ν)))
        Δ = (dα_U + dν_U)/U(-ν, 1/2, z)

        grad_α += Δ
        grad_β += -r2/(2*a_0^2)
    end
    R = sum(X) / N
    return [grad_α, grad_β]
end

"""
Return ∂ log ψ(X)/∂θ, the derivatives with respect to the variational parameters.
For the Tricomi states, ν follows α through the contact condition.
"""
function log_grad_ψ(X::Vector{Float64}, opt::Opt1D)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    α, β = θ
    a_0 = params.system.a_0
    cutoff = params.interp.cutoff

    grad_α = 0.0
    grad_β = 0.0
    N = length(X)
    h = 1e-8
    @inbounds @fastmath for i in 1:N, j in i+1:N
        r_raw = (X[i] - X[j])
        r_mag = max(abs(r_raw), cutoff)
        r2 = r_mag^2

        z_sqrt = α*r_mag/a_0

        dα_U = 2*ν * α * r2/a_0^2  * U_itp.U1(z_sqrt)
        # ∂U/∂ν dν/dα, with dν/dα = 1/(α (digamma(1/2-ν) - digamma(-ν))) from the contact condition
        dν_U = -U_itp.Uim(z_sqrt) / (h * α * (digamma(1/2 - ν) - digamma(-ν)))
        Δ = (dα_U + dν_U)/U_itp.U0(z_sqrt)

        grad_α += Δ
        grad_β += -r2/(2*a_0^2)
    end
    R = sum(X) / N
    return [grad_α, grad_β]
end
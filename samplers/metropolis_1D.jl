"""
Propose moving one random particle by up to `step_size` per coordinate (approaches closer than the hard
core in 3D, or `cutoff` in 1D, are rejected) and apply the Metropolis test, updating `X` in place.
`log_ψ` holds log|ψ(X)|². Return (1 if accepted else 0, the updated log|ψ|²); `X_prop` is work space.
"""
function metropolis_step_single!(X::Vector{Float64}, X_prop::Vector{Float64}, log_ψ::Float64, opt::Opt1D)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params
    δ = params.optim.step_size
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    α, β = θ
    N = length(X)

    k = rand(1:N)
    x_new = X[k] + δ * (2rand() - 1)
    X_prop[k] = x_new

    # Keep pairs at least `cutoff` apart (a regularisation: the 1D contact interaction has no hard core)
    @inbounds for j in 1:N
        if j == k; continue end
        if abs(x_new - X[j]) < cutoff
            return 0, log_ψ
        end
    end

    # Only the CM term and the pairs containing k change
    R = sum(X) / N
    R_new = R + (x_new - X[k]) / N
    mω_ħ = 2params.system.μ * params.system.ω / params.system.ħ
    log_ψ_CM_old = -N * mω_ħ * R^2
    log_ψ_CM_new = -N * mω_ħ * R_new^2
    Δ_CM = log_ψ_CM_new - log_ψ_CM_old

    old_pair_sum = 0.0
    new_pair_sum = 0.0
    @inbounds @fastmath for j in 1:N
        if j == k; continue end

        # Old pair (k, j)
        r_mag_old = max(abs(X[k] - X[j]), cutoff) + eps()
        r2_old    = r_mag_old^2
        z_old     = α * r_mag_old / a_0
        U_old_sq  = U_itp.U0(z_old)^2
        old_pair_sum += log(U_old_sq) - (β/a_0^2) * r2_old

        # New pair (k moved, j)
        r_mag_new = max(abs(x_new - X[j]), cutoff) + eps()
        r2_new    = r_mag_new^2
        z_new     = α * r_mag_new / a_0
        U_new_sq  = U_itp.U0(z_new)^2
        new_pair_sum += log(U_new_sq) - (β/a_0^2) * r2_new
    end
    Δ_J = new_pair_sum - old_pair_sum

    log_ratio = Δ_CM + Δ_J

    if log(rand()) < log_ratio
        X[k] = x_new
        return 1, log_ψ + log_ratio
    else
        return 0, log_ψ
    end
end

"""
Run the Metropolis chain from `X`, which is advanced in place: `burn_in*sample_every` moves, then `M`
samples taken every `sample_every` moves. Return the samples and the acceptance rate in percent.
"""
function generate_metropolis_samples!(X::Vector{Float64}, opt::Opt1D)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    N = params.system.N
    M = params.sampler.M
    sample_every = params.sampler.sample_every
    burn_in = params.sampler.burn_in

    X_prop = zeros(size(X))
    log_ψ = log_ψ_sq(X, opt)

    # Burn-in
    for i in 1:burn_in*sample_every
        _, log_ψ = metropolis_step_single!(X, X_prop, log_ψ, opt)
    end
    
    # Sampling
    samples_X = Array{Float64}(undef, M, N)
    accept_count = 0
    for i in 1:M
        for k in 1:sample_every
            acc, log_ψ = metropolis_step_single!(X, X_prop, log_ψ, opt)
            accept_count += acc
        end
        samples_X[i,:] = X 
    end
    
    accept_rate = accept_count / (M * sample_every) * 100
    return samples_X, accept_rate
end

"""
Return walker positions equilibrated from a fresh start (uniform in 1D, a cubic lattice with spacing
5a_s in 3D), after building `opt.U_itp` for the current ν.
"""
function burn_in_X!(opt::Opt1D)
    θ = opt.θ; params = opt.params

    a_0 = params.system.a_0
    N = params.system.N
    cutoff, interp_max, N_interp = params.interp.cutoff, params.interp.interp_max, params.interp.N_interp

    nsteps = 5 * params.sampler.burn_in * params.sampler.sample_every
    a_ho = sqrt(params.system.ħ / (2params.system.μ * params.system.ω))   # single-particle oscillator length
    X_init = 2 * sqrt(N) * a_ho .* (rand(N) .- 0.5)

    ν_contact_condition!(opt)
    U_itp = make_U_interp_r(-opt.ν, 1/2, θ[1]*cutoff/a_0, interp_max, floor(Int, N_interp*interp_max))
    opt.U_itp = U_itp
    
    X_prop = zeros(size(X_init))
    log_ψ = log_ψ_sq(X_init, opt)

    for _ in 1:nsteps
        _, log_ψ = metropolis_step_single!(X_init, X_prop, log_ψ, opt)
    end

    return X_init
end
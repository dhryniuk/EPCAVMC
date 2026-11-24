function generate_metropolis_samples!(X::Matrix{Float64}, opt::Opt3D)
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
    samples_X = Array{Float64}(undef, M, 3, N)
    accept_count = 0
    for i in 1:M
        for k in 1:sample_every
            acc, log_ψ = metropolis_step_single!(X, X_prop, log_ψ, opt)
            accept_count += acc
        end
        samples_X[i,:,:] .= X 
    end

    accept_rate = accept_count / (M*sample_every) * 100
    return samples_X, accept_rate
end

function burn_in_X!(opt::Opt3D)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    N = params.system.N
    cutoff, interp_max, N_interp = params.interp.cutoff, params.interp.interp_max, params.interp.N_interp

    nsteps = 5 * params.sampler.burn_in * params.sampler.sample_every

    function cubic_shell_init(N; a=1.0)
        X = zeros(3, N)
        count = 1
        X[:,1] .= 0.0

        shell = 1
        while count < N
            for x in -shell:shell, y in -shell:shell, z in -shell:shell
                if max(abs(x),abs(y),abs(z)) == shell
                    count += 1
                    X[:,count] .= a .* (x,y,z)
                    count == N && return X
                end
            end
            shell += 1
        end
        return X
    end

    # Start on cube shells of spacing 5a_s around the origin, so that no hard cores overlap
    X = cubic_shell_init(N; a=5*params.system.a_s)
    
    U_itp = make_U_interp_r(-ν, 3/2, θ[1]*cutoff/params.system.a_0, interp_max,
                            floor(Int, N_interp*interp_max), params.interp.cut_r)
    opt.U_itp = U_itp

    X_prop = zeros(size(X))
    log_ψ = log_ψ_sq(X, opt)

    for _ in 1:nsteps
        _, log_ψ = metropolis_step_single!(X, X_prop, log_ψ, opt)
    end

    return X
end
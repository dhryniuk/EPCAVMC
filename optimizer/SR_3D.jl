function SR!(X_init::Array{Float64}, opt::Opt3D_Iso; λ_rel::Float64=1e-3)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params; mpi_cache = opt.mpi_cache

    M = params.sampler.M
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    cut_r = params.interp.cut_r 
    
    comm = mpi_cache.comm
    rank = mpi_cache.rank
    nprocs = mpi_cache.nworkers
    root = 0

    interp_max = params.interp.interp_max
    N_interp = floor(Int, 1params.interp.N_interp * interp_max)
    U_itp = make_U_interp_r(-ν, 3/2, θ[1]*cutoff/a_0, interp_max, N_interp, cut_r)
    opt.U_itp = U_itp
    samples_X, acc_rate = generate_metropolis_samples!(X_init, opt)
    # Grid for the next step: twice the largest |r| bounds every pair distance, plus a margin
    params.interp.interp_max = θ[1] * maximum(sqrt.(sum(samples_X.^2, dims=2))) / a_0 * 5

    E_list = [ local_energy(samples_X[i,:,:], opt) for i in 1:M ]
    Δ_list = [ log_grad_ψ(samples_X[i,:,:], opt) for i in 1:M ]
    Δ = hcat(Δ_list...)
    Evec = collect(E_list)

    d = length(θ)
    sendE = Evec
    sendΔ = vec(Δ)

    recvE = rank == root ? zeros(Float64, M * nprocs) : nothing
    recvΔ = rank == root ? zeros(Float64, d * M * nprocs) : nothing

    MPI.Gather!(sendE, recvE, root, comm)
    MPI.Gather!(sendΔ, recvΔ, root, comm)

    if rank == root
        E_all = reshape(recvE, M * nprocs)
        Δ_all = reshape(recvΔ, d, M * nprocs)

        Ntot = length(E_all)
        Δ_avg = mean(Δ_all, dims=2)[:]
        E_avg = mean(E_all)
        EO = (Δ_all * E_all) / Ntot
        # Energy gradient g, in units of ħω so that η is dimensionless, and metric S from the
        # log-derivatives O = ∂log ψ/∂θ (columns of Δ_all)
        g = 2.0 * (EO .- E_avg .* Δ_avg) / (params.system.ħ * params.system.ω)

        S = (Δ_all * Δ_all') / Ntot .- (Δ_avg * Δ_avg')
        δθ = -(S + λ_rel * I(d)) \ g

        θ_new = θ .+ params.optim.η * δθ
        
        # Reject steps far larger than the last accepted one, and lower η
        if norm(θ_new - θ) > 5*params.aux.θ_diff  
            θ_new = θ
            params.optim.η = 0.98*params.optim.η
        else
            params.aux.θ_diff  = norm(θ_new - θ)
        end

        stderr = std(E_all) / sqrt(Ntot)
        return θ_new, E_avg, stderr, acc_rate, collect(E_all), samples_X[M,:,:]
    else
        return θ, NaN, NaN, acc_rate, nothing, samples_X[M,:,:]
    end
end

function sample_ground_state!(opt::Opt3D)
    θ = opt.θ; params = opt.params

    M = params.sampler.M
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    cut_r = params.interp.cut_r 

    ν_contact_condition!(opt)
    ν = opt.ν
    # Continue from the current walkers; burn in from scratch only if there are none
    X_init = isnothing(opt.X_last) ? burn_in_X!(opt) : opt.X_last

    interp_max = params.interp.interp_max
    N_interp = floor(Int, params.interp.N_interp * interp_max)
    U_itp = make_U_interp_r(-ν, 3/2, θ[1]*cutoff/a_0, interp_max, N_interp, cut_r)
    opt.U_itp = U_itp
    samples_X, acc = generate_metropolis_samples!(X_init, opt)

    E_list = [local_energy(samples_X[k,:,:], opt) for k in 1:M]

    Evec = collect(E_list)
    E_mean, E_std = _MC_mean_and_error(Evec, params, opt.mpi_cache)

    return E_mean, E_std, samples_X, E_list
end

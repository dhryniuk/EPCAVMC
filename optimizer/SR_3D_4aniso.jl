function _SR_radial_aniso!(X_init::Array{Float64}, opt::Opt3D_Aniso,
                           α::Float64; λ_rel::Float64=1e-3)
    θ = opt.θ
    ν = opt.ν
    params = opt.params
    mpi_cache = opt.mpi_cache

    M = params.sampler.M
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    cut_r = params.interp.cut_r

    comm = mpi_cache.comm
    rank = mpi_cache.rank
    nprocs = mpi_cache.nworkers
    root = 0

    interp_max = params.interp.interp_max
    interp_min = abs(α) * cutoff/a_0
    interp_max > interp_min || throw(ArgumentError(
        "interp_max must exceed |α|*cutoff/a_0 for Opt3D_4Aniso",
    ))
    N_interp = max(2, floor(Int, params.interp.N_interp * interp_max))
    opt.U_itp = make_U_interp_r(
        -ν, 3/2, interp_min, interp_max, N_interp, cut_r,
    )

    samples_X, acc_rate = generate_metropolis_samples!(X_init, opt)

    # Grid for the next step: twice the largest |r| bounds every pair distance, plus a margin
    max_radius_local = maximum(sqrt.(sum(samples_X.^2, dims=2)))
    max_radius = MPI.Allreduce(max_radius_local, MPI.MAX, comm)
    params.interp.interp_max = max(
        1.05 * 2.0 * abs(α)/a_0 * max_radius,
        1.05 * cut_r,
        1.05 * interp_min,
    )

    E_list = [local_energy(samples_X[i, :, :], opt) for i in 1:M]
    Δ_list = [log_grad_ψ(samples_X[i, :, :], opt) for i in 1:M]
    Δ = hcat(Δ_list...)
    Evec = collect(E_list)

    d = length(θ)
    recvE = rank == root ? zeros(Float64, M*nprocs) : nothing
    recvΔ = rank == root ? zeros(Float64, d*M*nprocs) : nothing
    MPI.Gather!(Evec, recvE, root, comm)
    MPI.Gather!(vec(Δ), recvΔ, root, comm)

    if rank == root
        E_all = reshape(recvE, M*nprocs)
        Δ_all = reshape(recvΔ, d, M*nprocs)

        Ntot = length(E_all)
        Δ_avg = mean(Δ_all, dims=2)[:]
        E_avg = mean(E_all)
        EO = (Δ_all * E_all)/Ntot
        # Energy gradient g, in units of ħω so that η is dimensionless, and metric S from the
        # log-derivatives O = ∂log ψ/∂θ (columns of Δ_all)
        g = 2.0 * (EO .- E_avg .* Δ_avg) / (params.system.ħ * params.system.ω)

        S = (Δ_all * Δ_all')/Ntot .- (Δ_avg * Δ_avg')
        # Regularisation relative to the mean diagonal of S
        traceS = sum(diag(S))
        λ = abs(traceS) > 0 ? λ_rel * traceS/d : λ_rel
        δθ = -(S + λ*I(d)) \ g
        θ_new = θ .+ params.optim.η * δθ

        # Reject steps with α ≤ 0 or far larger than the last accepted one, and lower η
        if θ_new[1] <= 0.0 || norm(θ_new - θ) > 5*params.aux.θ_diff
            θ_new = copy(θ)
            params.optim.η *= 0.98
        else
            params.aux.θ_diff = norm(θ_new - θ)
        end

        stderr = std(E_all)/sqrt(Ntot)
        return θ_new, E_avg, stderr, acc_rate, collect(E_all), samples_X[M, :, :]
    else
        return θ, NaN, NaN, acc_rate, nothing, samples_X[M, :, :]
    end
end

function SR!(X_init::Array{Float64}, opt::Opt3D_4Aniso;
             λ_rel::Float64=1e-3)
    α, _, _, _ = _unpack_4aniso(opt.θ)
    return _SR_radial_aniso!(X_init, opt, α; λ_rel=λ_rel)
end

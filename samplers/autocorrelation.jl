"""
Return the integrated autocorrelation time 1 + 2Σ_{k≥1} ρ(k), with `acf[k+1] = ρ(k)`, over the window k ≤ cτ (Sokal).
"""
function _autocorr_time(acf::Vector{Float64}; c=5)
    L = length(acf)
    τ = 1.0
    for k in 2:L
        τ_new = 1 + 2*sum(acf[2:k])
        if (k - 1) > c * τ_new
            break
        end
        τ = τ_new
    end
    return τ
end

"""
Return the error corrected for the autocorrelation of the chain `E`, `E_std_naive √τ`, a `sample_every`
adapted to bring τ towards `τ_0`, and τ itself.
"""
function _rescale_MC_error(E_std_naive, E, params::Parameters)
    N = length(E)
    μ = mean(E)

    # Autocorrelation function, acf[k+1] = ρ(k)
    C0 = sum((E .- μ).^2) / N

    acf = Vector{Float64}(undef, N)
    @inbounds for k in 0:N-1
        s = 0.0
        m = N - k
        for i in 1:m
            s += (E[i] - μ) * (E[i+k] - μ)
        end
        acf[k+1] = s / (m * C0)
    end

    τ = _autocorr_time(acf)

    E_std_corrected = E_std_naive * sqrt(τ)

    factor = clamp(1 + τ - params.aux.τ_0 , 0.8, 2.0)
    sample_every = min(max(1, round(Int, params.sampler.sample_every * factor)), params.sampler.max_sample_every)

    return E_std_corrected, sample_every, τ
end

"""
Return the mean and autocorrelation-corrected error of the samples of all MPI ranks. Each rank's samples
form one Markov chain, so τ is estimated per chain and averaged over the ranks.
"""
function _MC_mean_and_error(E::Vector{Float64}, params::Parameters, mpi_cache::MPI_cache)
    comm = mpi_cache.comm

    n_tot       = MPI.Allreduce(length(E), +, comm)
    E_mean      = MPI.Allreduce(sum(E), +, comm) / n_tot
    E_std_naive = sqrt(MPI.Allreduce(sum(abs2, E .- E_mean), +, comm) / (n_tot - 1) / n_tot)

    _, _, τ_local = _rescale_MC_error(E_std_naive, E, params)
    τ = MPI.Allreduce(τ_local, +, comm) / mpi_cache.nworkers

    return E_mean, E_std_naive * sqrt(τ)
end

"""
Return the step size scaled by `(a_old/a_target)^η`, clamped to `[fmin, fmax]`, which steers the
acceptance rate (in percent) towards `a_target`.
"""
function _adjust_step_size(s_old, a_old::Float64; a_target=30.0, η=0.5, fmin=0.5, fmax=2.0)
    f = (a_old / a_target)^η
    f = clamp(f, fmin, fmax)
    return s_old * f
end
export PartialWaveOBDM3D, PartialWaveSpectrum3D, full_ρ_3D, partial_wave_spectrum_3D, partial_wave_observables_3D

"""
Radial partial-wave representation of the OBDM of an isotropic 3D trap, on uniform radial shells
with centres `grid` and volumes `shell_volumes`.

`ρ_l[:, :, l+1]` stores `ρ_l(r,r')/(4π)`. Diagonalising `D * ρ_l[:, :, l+1] * D` with
`D = Diagonal(sqrt.(shell_volumes))` gives the occupation numbers of one magnetic sublevel of
angular momentum `l`, which is `2l+1`-fold degenerate.
"""
struct PartialWaveOBDM3D
    grid::Vector{Float64}
    shell_volumes::Vector{Float64}
    ρ_l::Array{Float64,3}
end

"""
Eigendecomposition of `PartialWaveOBDM3D`, per `l` and as one list `eigenvalues` in which each
eigenvalue of block `l` is repeated `2l+1` times.
"""
struct PartialWaveSpectrum3D
    eigenvalues_by_l::Matrix{Float64}
    eigenvectors_by_l::Vector{Matrix{Float64}}
    eigenvalues::Vector{Float64}
end

@inline function _random_unit_vector_3D()
    φ = 2π * rand()
    cos_θ = 2.0 * rand() - 1.0
    sin_θ = sqrt(max(0.0, 1.0 - cos_θ^2))
    return sin_θ * cos(φ), sin_θ * sin(φ), cos_θ
end

@inline function _centre_of_mass_3D(R::AbstractMatrix{Float64})
    cmx, cmy, cmz = 0.0, 0.0, 0.0
    @inbounds for i in axes(R, 2)
        cmx += R[1, i]
        cmy += R[2, i]
        cmz += R[3, i]
    end
    inv_N = 1.0 / size(R, 2)
    return cmx * inv_N, cmy * inv_N, cmz * inv_N
end

"""
Return the wavefunction ratio for moving particle `j` of `R`, whose centre of mass is `cm`, to
`(xp1,xp2,xp3)` in the isotropic 3D ansatz. This mirrors `log_ψ_sq(::Opt3D_Iso)` but updates only
the centre-of-mass term and the pairs containing `j`, so it costs O(N).
"""
function _ψ_ratio_fast_3D(R::AbstractMatrix{Float64}, j::Int, xp1::Float64, xp2::Float64, xp3::Float64, cm::NTuple{3,Float64}, opt::Opt3D_Iso)
    α, β = opt.θ
    params = opt.params
    U_itp = opt.U_itp
    N = size(R, 2)
    inv_a0_2 = 1.0 / params.system.a_0^2
    a_s2 = params.system.a_s^2
    cutoff2 = params.interp.cutoff^2

    old1, old2, old3 = R[1, j], R[2, j], R[3, j]
    cmx, cmy, cmz = cm
    inv_N = 1.0 / N
    cmx_new = cmx + (xp1 - old1) * inv_N
    cmy_new = cmy + (xp2 - old2) * inv_N
    cmz_new = cmz + (xp3 - old3) * inv_N

    Δlog_sq = -N * (2params.system.μ * params.system.ω / params.system.ħ) *
              (cmx_new^2 + cmy_new^2 + cmz_new^2 - cmx^2 - cmy^2 - cmz^2)

    @inbounds for k in 1:N
        k == j && continue
        r2_old = (old1 - R[1, k])^2 + (old2 - R[2, k])^2 + (old3 - R[3, k])^2
        r2_new = (xp1 - R[1, k])^2 + (xp2 - R[2, k])^2 + (xp3 - R[3, k])^2

        # The trial state vanishes inside the physical hard-sphere core
        r2_new <= a_s2 && return 0.0

        rtilde2_old = max(r2_old, cutoff2) * inv_a0_2
        rtilde2_new = max(r2_new, cutoff2) * inv_a0_2
        u_old = U_itp.U0(α * sqrt(rtilde2_old))
        u_new = U_itp.U0(α * sqrt(rtilde2_new))

        iszero(u_new) && return 0.0
        iszero(u_old) && throw(DomainError(r2_old, "an OBDM source configuration has zero trial-state amplitude"))

        Δlog_sq += 2.0 * (log(abs(u_new)) - log(abs(u_old)))
        Δlog_sq -= β * (rtilde2_new - rtilde2_old)
    end

    return exp(0.5 * Δlog_sq)
end

"""
Add the sample `R` to the partial-wave sums: each particle, binned to its radial shell of width
`r_max/length(grid)`, is moved to random directions on every grid shell, and the ratios are
accumulated with weights `P_l(cos γ)`.
"""
function _accumulate_partial_waves!(accum::Array{Float64,3}, R::AbstractMatrix{Float64}, grid::Vector{Float64}, r_max::Float64, opt::Opt3D_Iso, lmax::Int, angular_samples::Int)
    ng = length(grid)
    dr = r_max / ng
    cm = _centre_of_mass_3D(R)

    @inbounds for j in axes(R, 2)
        r1, r2, r3 = R[1, j], R[2, j], R[3, j]
        radius = sqrt(r1^2 + r2^2 + r3^2)
        radius > r_max && continue
        i_src = min(floor(Int, radius / dr) + 1, ng)

        if radius > 0
            src1, src2, src3 = r1 / radius, r2 / radius, r3 / radius
        else
            # Probability zero for sampled positions; any axis works for a particle at the origin
            src1, src2, src3 = 0.0, 0.0, 1.0
        end

        for ip in 1:ng, _ in 1:angular_samples
            u1, u2, u3 = _random_unit_vector_3D()
            ratio = _ψ_ratio_fast_3D(R, j, grid[ip] * u1, grid[ip] * u2, grid[ip] * u3, cm, opt)
            μ = clamp(src1 * u1 + src2 * u2 + src3 * u3, -1.0, 1.0)

            # Legendre polynomials P_l(μ) by upward recurrence
            accum[i_src, ip, 1] += ratio
            lmax == 0 && continue
            p_prev, p_curr = 1.0, μ
            accum[i_src, ip, 2] += ratio * p_curr
            for ell in 2:lmax
                p_next = ((2ell - 1) * μ * p_curr - (ell - 1) * p_prev) / ell
                accum[i_src, ip, ell + 1] += ratio * p_next
                p_prev, p_curr = p_curr, p_next
            end
        end
    end
    return accum
end

"""
Estimate the partial-wave blocks `0 <= l <= lmax` of the isotropic 3D OBDM on `n_shells` uniform
radial shells spanning `0 <= r <= r_max`, pooling the samples of all MPI ranks.

The same wavefunction ratios are reused for every `l`. The blocks hold the occupations of a single
`m` sublevel; multiply traces and spectral sums by `2l+1` when combining blocks.
"""
function full_ρ_3D(samples::Array{Float64,3}, r_max::Real, n_shells::Int, opt::Opt3D_Iso; lmax::Int=8, angular_samples::Int=1)
    size(samples, 2) == 3 || throw(DimensionMismatch("3D samples must have shape (M, 3, N)"))
    r_max > 0 || throw(ArgumentError("r_max must be positive"))
    n_shells >= 2 || throw(ArgumentError("n_shells must be at least 2"))
    lmax >= 0 || throw(ArgumentError("lmax must be non-negative"))
    angular_samples >= 1 || throw(ArgumentError("angular_samples must be positive"))

    edges = collect(range(0.0, Float64(r_max), length=n_shells + 1))
    grid = (edges[1:end-1] .+ edges[2:end]) ./ 2
    shell_volumes = @. (4π / 3) * (edges[2:end]^3 - edges[1:end-1]^3)

    accum = zeros(Float64, n_shells, n_shells, lmax + 1)
    M = size(samples, 1)
    for k in 1:M
        _accumulate_partial_waves!(accum, view(samples, k, :, :), grid, Float64(r_max), opt, lmax, angular_samples)
    end

    # Pool the samples of all ranks (none to pool without MPI, opt.mpi_cache.comm = nothing)
    comm = opt.mpi_cache.comm
    accum = _sum_over_ranks(accum, comm)
    normalization = _sum_over_ranks(M, comm) * angular_samples
    ρ_l = accum ./ (normalization .* shell_volumes)    # row i is divided by the source shell volume

    # Every exact partial-wave block is Hermitian. Symmetrisation reduces the
    # independent row-wise Monte Carlo noise without altering its expectation.
    for ell_idx in axes(ρ_l, 3)
        block = view(ρ_l, :, :, ell_idx)
        block .= (block .+ block') ./ 2
    end

    return PartialWaveOBDM3D(grid, shell_volumes, ρ_l)
end

"""
Diagonalise every partial-wave block. `eigenvalues` repeats each eigenvalue `2l+1` times, as needed
by `partial_wave_observables_3D`.
"""
function partial_wave_spectrum_3D(obdm::PartialWaveOBDM3D)
    ng, _, nblocks = size(obdm.ρ_l)
    D = Diagonal(sqrt.(obdm.shell_volumes))

    eigenvalues_by_l = zeros(Float64, ng, nblocks)
    eigenvectors_by_l = Vector{Matrix{Float64}}(undef, nblocks)
    eigenvalues = Float64[]
    for ell_idx in 1:nblocks
        decomposition = eigen(Symmetric(D * view(obdm.ρ_l, :, :, ell_idx) * D))
        eigenvalues_by_l[:, ell_idx] .= decomposition.values
        eigenvectors_by_l[ell_idx] = D \ decomposition.vectors
        degeneracy = 2(ell_idx - 1) + 1
        for value in decomposition.values, _ in 1:degeneracy
            push!(eigenvalues, value)
        end
    end

    return PartialWaveSpectrum3D(eigenvalues_by_l, eigenvectors_by_l, eigenvalues)
end

"""
Return the Euclidean projection of `eigenvalues` onto the non-negative spectra with sum `target_trace`.
"""
function _project_occupations_to_trace(eigenvalues::Vector{Float64}, target_trace::Float64)
    target_trace > 0 || throw(ArgumentError("target_trace must be positive"))
    sorted_values = sort(eigenvalues; rev=true)
    shifted_cumsum = cumsum(sorted_values) .- target_trace
    active_count = 0
    @inbounds for i in eachindex(sorted_values)
        if sorted_values[i] - shifted_cumsum[i] / i > 0
            active_count = i
        end
    end
    active_count > 0 || throw(DomainError(eigenvalues, "could not project the OBDM spectrum onto the occupation simplex"))
    shift = shifted_cumsum[active_count] / active_count
    return max.(eigenvalues .- shift, 0.0)
end

"""
Compute normalised one-body correlation measures from a partial-wave spectrum.

The raw Monte Carlo spectrum is projected onto the nearest non-negative spectrum with trace
`particle_number`. This trace-constrained PSD projection removes paired positive/negative noise
without the positive bias caused by clipping only the negative eigenvalues. Warnings flag a trace
far from N or a large correction; they must still be checked when increasing `lmax`, the radial
grid, and the angular sample count.
"""
function partial_wave_observables_3D(spectrum::PartialWaveSpectrum3D, particle_number::Integer; trace_rtol::Real=0.05, spectral_correction_rtol::Real=0.01)
    particle_number > 0 || throw(ArgumentError("particle_number must be positive"))
    N = Float64(particle_number)
    λ = spectrum.eigenvalues

    occupations = _project_occupations_to_trace(λ, N)
    probabilities = occupations ./ N
    purity = sum(abs2, probabilities)
    condensate_fraction = maximum(probabilities)

    trace_fraction = sum(λ) / N
    if !isapprox(trace_fraction, 1.0; rtol=trace_rtol, atol=trace_rtol)
        @warn "partial-wave OBDM trace has not converged to N" trace=sum(λ) target=particle_number trace_fraction=trace_fraction
    end
    correction_fraction = norm(occupations - λ) / N
    if correction_fraction > spectral_correction_rtol
        @warn "partial-wave OBDM spectrum has substantial non-PSD Monte Carlo noise" correction_fraction=correction_fraction negative_weight=sum(max.(-λ, 0.0))
    end

    return (
        S1 = -sum(p > 0 ? p * log(p) : 0.0 for p in probabilities),
        S2 = -log(purity),
        K = 1.0 / purity,
        depletion = 1.0 - condensate_fraction,
        condensate_fraction = condensate_fraction,
        occupations = occupations,
        trace_fraction = trace_fraction,
    )
end

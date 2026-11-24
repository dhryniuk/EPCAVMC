export PartialWaveOBDM3D, PartialWaveSpectrum3D,
       radial_shell_grid, full_ρ_3D, partial_wave_spectrum_3D,
       partial_wave_observables_3D

"""
Radial partial-wave representation of an isotropic three-dimensional OBDM.

`ρ_l[:, :, l+1]` stores `ρ_l(r,r')/(4π)`. With the shell-volume
quadrature `shell_volumes`, diagonalising

    Diagonal(sqrt.(shell_volumes)) * ρ_l[:, :, l+1] *
    Diagonal(sqrt.(shell_volumes))

gives the occupation numbers for one magnetic sublevel of angular momentum
`l`. The corresponding degeneracy is `2l+1`.
"""
struct PartialWaveOBDM3D
    grid::Vector{Float64}
    shell_volumes::Vector{Float64}
    ρ_l::Array{Float64,3}
    angular_samples::Int
end

"""
Eigendecomposition and trace diagnostics for `PartialWaveOBDM3D`.
"""
struct PartialWaveSpectrum3D
    eigenvalues_by_l::Matrix{Float64}
    eigenvectors_by_l::Vector{Matrix{Float64}}
    weighted_blocks::Array{Float64,3}
    eigenvalues::Vector{Float64}
    eigenvalue_l::Vector{Int}
    trace_by_l::Vector{Float64}
    total_trace::Float64
    positive_trace::Float64
    negative_weight::Float64
end

"""
Return `n_shells` uniformly spaced radial shell centres spanning
`0 <= r <= r_max`. The associated cell edges are `0:dr:r_max`.
"""
function radial_shell_grid(r_max::Real, n_shells::Integer)
    r_max > 0 || throw(ArgumentError("r_max must be positive"))
    n_shells >= 2 || throw(ArgumentError("n_shells must be at least 2"))

    edges = collect(range(0.0, Float64(r_max), length=Int(n_shells) + 1))
    return (edges[1:end-1] .+ edges[2:end]) ./ 2
end

function _radial_cell_edges(grid::AbstractVector{<:Real})
    length(grid) >= 2 || throw(ArgumentError("the radial grid needs at least two points"))
    all(isfinite, grid) || throw(ArgumentError("the radial grid must be finite"))
    all(diff(grid) .> 0) || throw(ArgumentError("the radial grid must be strictly increasing"))
    first(grid) > 0 || throw(ArgumentError(
        "the radial grid must contain shell centres, not the origin; use radial_shell_grid",
    ))

    ng = length(grid)
    edges = Vector{Float64}(undef, ng + 1)
    edges[1] = max(0.0, Float64(grid[1]) - (Float64(grid[2]) - Float64(grid[1])) / 2)
    @inbounds for i in 2:ng
        edges[i] = (Float64(grid[i-1]) + Float64(grid[i])) / 2
    end
    edges[end] = Float64(grid[end]) + (Float64(grid[end]) - Float64(grid[end-1])) / 2
    return edges
end

@inline function _random_unit_vector_3D()
    φ = 2π * rand()
    cos_θ = 2.0 * rand() - 1.0
    sin_θ = sqrt(max(0.0, 1.0 - cos_θ^2))
    return sin_θ * cos(φ), sin_θ * sin(φ), cos_θ
end

"""
Return the wavefunction ratio for moving particle `j` to `(xp1,xp2,xp3)` in the
isotropic 3D ansatz. This mirrors `log_ψ_sq(::Opt3D_Iso)` but updates only
the centre-of-mass term and pairs containing `j`, so it costs O(N).
"""
function _ψ_ratio_fast_3D(
    R::AbstractMatrix{<:Real},
    j::Int,
    xp1::Float64,
    xp2::Float64,
    xp3::Float64,
    opt::Opt3D_Iso,
)
    α, β = opt.θ
    params = opt.params
    U_itp = opt.U_itp
    N = size(R, 2)
    a0 = params.system.a_0
    a_s2 = params.system.a_s^2
    cutoff2 = params.interp.cutoff^2

    cmx = 0.0
    cmy = 0.0
    cmz = 0.0
    @inbounds for i in 1:N
        cmx += R[1, i]
        cmy += R[2, i]
        cmz += R[3, i]
    end
    inv_N = 1.0 / N
    cmx *= inv_N
    cmy *= inv_N
    cmz *= inv_N

    old1 = Float64(R[1, j])
    old2 = Float64(R[2, j])
    old3 = Float64(R[3, j])
    cmx_new = cmx + (xp1 - old1) * inv_N
    cmy_new = cmy + (xp2 - old2) * inv_N
    cmz_new = cmz + (xp3 - old3) * inv_N

    Δlog_sq = -N * (2params.system.μ * params.system.ω / params.system.ħ) * (
        cmx_new^2 + cmy_new^2 + cmz_new^2 -
        cmx^2 - cmy^2 - cmz^2
    )

    inv_a0_2 = 1.0 / a0^2
    @inbounds for k in 1:N
        k == j && continue

        dx_old = old1 - R[1, k]
        dy_old = old2 - R[2, k]
        dz_old = old3 - R[3, k]
        r2_old = dx_old^2 + dy_old^2 + dz_old^2

        dx_new = xp1 - R[1, k]
        dy_new = xp2 - R[2, k]
        dz_new = xp3 - R[3, k]
        r2_new = dx_new^2 + dy_new^2 + dz_new^2

        # The trial state vanishes inside the physical hard-sphere core
        r2_new <= a_s2 && return 0.0

        rtilde2_old = max(r2_old, cutoff2) * inv_a0_2
        rtilde2_new = max(r2_new, cutoff2) * inv_a0_2
        u_old = U_itp.U0(α * sqrt(rtilde2_old))
        u_new = U_itp.U0(α * sqrt(rtilde2_new))

        iszero(u_new) && return 0.0
        iszero(u_old) && throw(DomainError(
            r2_old,
            "an OBDM source configuration has zero trial-state amplitude",
        ))

        Δlog_sq += 2.0 * (log(abs(u_new)) - log(abs(u_old)))
        Δlog_sq -= β * (rtilde2_new - rtilde2_old)
    end

    return exp(0.5 * Δlog_sq)
end

@inline function _radial_bin(edges::Vector{Float64}, radius::Float64)
    radius < edges[1] && return 0
    radius > edges[end] && return 0
    idx = searchsortedlast(edges, radius)
    return idx == length(edges) ? length(edges) - 1 : idx
end

"""
Add the sample `R` to the partial-wave sums: each particle, binned to its radial shell, is moved to
random directions on every grid shell, and the ratios are accumulated with weights `P_l(cos γ)`.
"""
function _accumulate_partial_waves!(
    accum::Array{Float64,3},
    R::AbstractMatrix{<:Real},
    grid::Vector{Float64},
    edges::Vector{Float64},
    opt::Opt3D_Iso,
    lmax::Int,
    angular_samples::Int,
)
    N = size(R, 2)
    ng = length(grid)

    @inbounds for j in 1:N
        r1 = Float64(R[1, j])
        r2 = Float64(R[2, j])
        r3 = Float64(R[3, j])
        radius = sqrt(r1^2 + r2^2 + r3^2)
        i_src = _radial_bin(edges, radius)
        i_src == 0 && continue

        if radius > 0
            inv_radius = 1.0 / radius
            src1 = r1 * inv_radius
            src2 = r2 * inv_radius
            src3 = r3 * inv_radius
        else
            # Probability zero for sampled positions; any axis works for a particle at the origin
            src1, src2, src3 = 0.0, 0.0, 1.0
        end

        for ip in 1:ng
            target_radius = grid[ip]
            for _ in 1:angular_samples
                u1, u2, u3 = _random_unit_vector_3D()
                ratio = _ψ_ratio_fast_3D(
                    R, j,
                    target_radius * u1,
                    target_radius * u2,
                    target_radius * u3,
                    opt,
                )
                μ = clamp(src1 * u1 + src2 * u2 + src3 * u3, -1.0, 1.0)

                accum[i_src, ip, 1] += ratio
                lmax == 0 && continue

                p_prev = 1.0
                p_curr = μ
                accum[i_src, ip, 2] += ratio * p_curr
                for ell in 2:lmax
                    p_next = ((2ell - 1) * μ * p_curr - (ell - 1) * p_prev) / ell
                    accum[i_src, ip, ell + 1] += ratio * p_next
                    p_prev, p_curr = p_curr, p_next
                end
            end
        end
    end
    return accum
end

"""
Estimate all isotropic partial-wave blocks `0 <= l <= lmax` of the 3D OBDM.

The same wavefunction-ratio evaluation is reused for every `l`. The returned
blocks contain occupations for a single `m` sublevel; multiply traces and
spectral sums by `2l+1` when combining blocks.
"""
function full_ρ_3D(
    samples::Array{Float64,3},
    grid::AbstractVector{<:Real},
    opt::Opt3D_Iso;
    lmax::Integer=8,
    angular_samples::Integer=1,
)
    size(samples, 2) == 3 || throw(DimensionMismatch(
        "3D samples must have shape (M, 3, N)",
    ))
    lmax >= 0 || throw(ArgumentError("lmax must be non-negative"))
    angular_samples >= 1 || throw(ArgumentError("angular_samples must be positive"))

    grid_vec = Float64.(grid)
    edges = _radial_cell_edges(grid_vec)
    ng = length(grid_vec)
    shell_volumes = @. (4π / 3) * (edges[2:end]^3 - edges[1:end-1]^3)
    local_accum = zeros(Float64, ng, ng, Int(lmax) + 1)

    M = size(samples, 1)
    for sample_idx in 1:M
        R = @view samples[sample_idx, :, :]
        _accumulate_partial_waves!(
            local_accum,
            R,
            grid_vec,
            edges,
            opt,
            Int(lmax),
            Int(angular_samples),
        )
    end

    # Pool the samples of all ranks (none to pool without MPI, opt.mpi_cache.comm = nothing)
    comm = opt.mpi_cache.comm
    global_accum = _sum_over_ranks(local_accum, comm)
    M_total = _sum_over_ranks(M, comm)
    normalization = M_total * Int(angular_samples)

    ρ_l = similar(global_accum)
    @inbounds for ell_idx in axes(ρ_l, 3), i in 1:ng, j in 1:ng
        ρ_l[i, j, ell_idx] = global_accum[i, j, ell_idx] /
                               (normalization * shell_volumes[i])
    end

    # Every exact partial-wave block is Hermitian. Symmetrisation reduces the
    # independent row-wise Monte Carlo noise without altering its expectation.
    @inbounds for ell_idx in axes(ρ_l, 3)
        block = @view ρ_l[:, :, ell_idx]
        block .= (block .+ block') ./ 2
    end

    return PartialWaveOBDM3D(
        grid_vec,
        shell_volumes,
        ρ_l,
        Int(angular_samples),
    )
end

"""
Diagonalise every partial-wave block. `eigenvalues` repeats each eigenvalue
`2l+1` times, as needed by `partial_wave_observables_3D`.
"""
function partial_wave_spectrum_3D(obdm::PartialWaveOBDM3D)
    ng = length(obdm.grid)
    nblocks = size(obdm.ρ_l, 3)
    D = Diagonal(sqrt.(obdm.shell_volumes))

    eigenvalues_by_l = zeros(Float64, ng, nblocks)
    eigenvectors_by_l = Vector{Matrix{Float64}}(undef, nblocks)
    weighted_blocks = similar(obdm.ρ_l)
    expanded_eigenvalues = Float64[]
    expanded_l = Int[]
    trace_by_l = zeros(Float64, nblocks)
    total_trace = 0.0
    positive_trace = 0.0
    negative_weight = 0.0

    for ell_idx in 1:nblocks
        ell = ell_idx - 1
        weighted = D * (@view obdm.ρ_l[:, :, ell_idx]) * D
        weighted = Matrix(Symmetric(weighted))
        weighted_blocks[:, :, ell_idx] .= weighted
        decomposition = eigen(Symmetric(weighted))
        values = real.(decomposition.values)
        vectors_physical = D \ decomposition.vectors

        eigenvalues_by_l[:, ell_idx] .= values
        eigenvectors_by_l[ell_idx] = vectors_physical
        trace_by_l[ell_idx] = sum(values)

        degeneracy = 2ell + 1
        total_trace += degeneracy * sum(values)
        positive_trace += degeneracy * sum(max.(values, 0.0))
        negative_weight += degeneracy * sum(max.(-values, 0.0))
        for value in values, _ in 1:degeneracy
            push!(expanded_eigenvalues, value)
            push!(expanded_l, ell)
        end
    end

    return PartialWaveSpectrum3D(
        eigenvalues_by_l,
        eigenvectors_by_l,
        weighted_blocks,
        expanded_eigenvalues,
        expanded_l,
        trace_by_l,
        total_trace,
        positive_trace,
        negative_weight,
    )
end

"""
Return the Euclidean projection of `eigenvalues` onto the non-negative spectra with sum `target_trace`,
and the common shift subtracted from the eigenvalues.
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
    active_count > 0 || throw(DomainError(
        eigenvalues,
        "could not project the OBDM spectrum onto the occupation simplex",
    ))
    shift = shifted_cumsum[active_count] / active_count
    return max.(eigenvalues .- shift, 0.0), shift
end

"""
Compute normalised one-body correlation measures from a partial-wave spectrum.

The raw Monte Carlo spectrum is projected onto the nearest non-negative
spectrum with trace `particle_number`. This trace-constrained PSD projection
removes paired positive/negative noise without the positive bias caused by
clipping only the negative eigenvalues. The returned diagnostics must still be
checked when increasing `lmax`, the radial grid, and the angular sample count.
"""
function partial_wave_observables_3D(
    spectrum::PartialWaveSpectrum3D,
    particle_number::Integer;
    trace_rtol::Real=0.05,
    spectral_correction_rtol::Real=0.01,
)
    particle_number > 0 || throw(ArgumentError("particle_number must be positive"))
    target_trace = Float64(particle_number)
    occupations, projection_shift = _project_occupations_to_trace(
        spectrum.eigenvalues,
        target_trace,
    )
    probabilities = occupations ./ target_trace
    purity = sum(abs2, probabilities)
    S1 = -sum(p > 0 ? p * log(p) : 0.0 for p in probabilities)
    S2 = -log(purity)
    K = 1.0 / purity
    condensate_fraction = maximum(probabilities)

    trace_fraction = spectrum.total_trace / particle_number
    positive_trace_fraction = spectrum.positive_trace / particle_number
    spectral_correction = norm(occupations - spectrum.eigenvalues)
    spectral_correction_fraction = spectral_correction / particle_number
    if !isapprox(trace_fraction, 1.0; rtol=trace_rtol, atol=trace_rtol)
        @warn "partial-wave OBDM trace has not converged to N" trace=spectrum.total_trace target=particle_number trace_fraction=trace_fraction
    end
    if spectral_correction_fraction > spectral_correction_rtol
        @warn "partial-wave OBDM spectrum has substantial non-PSD Monte Carlo noise" correction=spectral_correction correction_fraction=spectral_correction_fraction negative_weight=spectrum.negative_weight
    end

    return (
        S1=S1,
        S2=S2,
        K=K,
        purity=purity,
        depletion=1.0 - condensate_fraction,
        condensate_fraction=condensate_fraction,
        probabilities=probabilities,
        occupations=occupations,
        trace=spectrum.total_trace,
        trace_fraction=trace_fraction,
        positive_trace=spectrum.positive_trace,
        positive_trace_fraction=positive_trace_fraction,
        negative_weight=spectrum.negative_weight,
        projection_shift=projection_shift,
        spectral_correction=spectral_correction,
        spectral_correction_fraction=spectral_correction_fraction,
    )
end

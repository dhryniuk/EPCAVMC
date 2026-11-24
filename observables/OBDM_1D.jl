"""
Return log[ψ(R with particle `j` moved to `xp`)/ψ(R)], updating only the CM term and the pairs containing `j`.
"""
function _log_ψ_ratio_fast(R::Vector{Float64}, j::Int, xp::Float64, θ::Vector{Float64}, U_itp::UInterp, params::Parameters)
    @inbounds @fastmath begin
        α, β = θ
        N = params.system.N
        a0 = params.system.a_0
        cutoff = params.interp.cutoff

        # Change of the CM term of log ψ²
        sumR = 0.0
        for xi in R
            sumR += xi
        end
        Rcm = sumR / N
        δ = (xp - R[j]) / N
        Rcm_new = Rcm + δ
        Δlog_CM_sq = -N * (2params.system.μ * params.system.ω / params.system.ħ) * (Rcm_new^2 - Rcm^2)

        # Change of the pair terms containing j
        Δlog_J_sq = 0.0
        for k in 1:N
            if k == j
                continue
            end

            # Old separation, clamped at the cutoff as in log_ψ_sq
            r_old_mag = abs(R[j] - R[k])
            if r_old_mag < cutoff
                r_old_mag = cutoff
            end
            r_old2 = r_old_mag^2
            z_old_sqrt = α * r_old_mag / a0
            logU_old = log(U_itp.U0(z_old_sqrt))

            # New separation
            r_new_mag = abs(xp - R[k])
            if r_new_mag < cutoff
                r_new_mag = cutoff
            end
            r_new2 = r_new_mag^2
            z_new_sqrt = α * r_new_mag / a0
            logU_new = log(U_itp.U0(z_new_sqrt))

            Δlog_J_sq += 2.0 * (logU_new - logU_old) - (β / (a0^2)) * (r_new2 - r_old2)
        end

        Δlog_sq = Δlog_CM_sq + Δlog_J_sq
        return 0.5 * Δlog_sq
    end
end

"""Return ψ(R with particle `j` moved to `xp`)/ψ(R)."""
_ψ_ratio_fast(R::Vector{Float64}, j::Int, xp::Float64, θ::Vector{Float64}, U_itp::UInterp, params::Parameters) = exp(_log_ψ_ratio_fast(R, j, xp, θ, U_itp, params))

"""
Fill `ρ` with the OBDM estimate of one sample: each particle, binned to its nearest grid point (row), is
moved to every grid point (column).
"""
function _per_sample_ρ!(R::Vector{Float64}, grid::Vector{Float64}, θ::Vector{Float64}, U_itp::UInterp, params::Parameters, ρ::Matrix{Float64})
    ng = length(grid)
    N = length(R)
    ρ .= 0.0

    for j in 1:N
        # Nearest grid point to particle j
        iidx    = 1
        min_d   = abs(grid[1] - R[j])
        @inbounds for ig in 2:ng
            d = abs(grid[ig] - R[j])
            if d < min_d
                min_d = d
                iidx  = ig
            end
        end
        
        for ip in 1:ng
            ρ[iidx, ip] += _ψ_ratio_fast(R, j, grid[ip], θ, U_itp, params)
        end
    end
    return ρ
end

"""
Add the conditional-orbital OBDM estimate of one sample to `ρ`: for each particle `j`, the wavefunction with
`j` moved over the grid (others fixed), normalised on the grid, u_j = ψ_j/‖ψ_j‖, contributes u_j u_jᵀ.
Uses the identity ρ(x,x')/N = ⟨φ_j(x)φ_j(x')⟩ with φ_j the normalised conditional orbital.
`W` is a (length(grid) × N) work matrix.
"""
function _per_sample_ρ_conditional!(R::Vector{Float64}, grid::Vector{Float64}, θ::Vector{Float64}, U_itp::UInterp, params::Parameters, ρ::Matrix{Float64}, W::Matrix{Float64})
    for j in eachindex(R)
        u = view(W, :, j)
        for ip in eachindex(grid)
            u[ip] = _log_ψ_ratio_fast(R, j, grid[ip], θ, U_itp, params)
        end
        u .= exp.(u .- maximum(u))      # shift avoids overflow; the constant drops out on normalisation
        u ./= sqrt(sum(abs2, u))
    end
    mul!(ρ, W, W', 1.0, 1.0)            # ρ += Σ_j u_j u_jᵀ
    return ρ
end

"""
Estimate the OBDM ρ(x, x') on the uniform `grid` from `samples` (one row per sample). With `comm`, pool the
samples of all ranks; without it (no MPI), use only the local ones. The result is symmetrised and normalised
per unit length, so that Σ_x ρ(x,x)Δx = N.

`estimator = :conditional` (default) averages the normalised conditional orbitals φ_j(x)φ_j(x'); `:ratio` is
the McMillan estimator Σ_j δ(x-x_j) ψ_j(x')/ψ(R), binned to the grid. Both cost N² × length(grid) wavefunction
updates per sample; the conditional one has a far smaller variance (it is the ratio estimator with the
position of the moved particle integrated out) and needs no binning of x_j. The grid must cover the cloud.
"""
function full_ρ(samples::Matrix{Float64}, grid::Vector{Float64}, θ::Vector{Float64}, U_itp::UInterp, params::Parameters, comm::Union{MPI.Comm, Nothing}=nothing; estimator::Symbol=:conditional)
    estimator in (:conditional, :ratio) || throw(ArgumentError("estimator must be :conditional or :ratio"))
    M  = size(samples, 1)
    ng = length(grid)

    ρ = zeros(Float64, ng, ng)
    if estimator == :conditional
        W = zeros(Float64, ng, size(samples, 2))
        for k in 1:M
            _per_sample_ρ_conditional!(samples[k, :], grid, θ, U_itp, params, ρ, W)
        end
    else
        ρ_temp = zeros(Float64, ng, ng)
        for k in 1:M
            ρ .+= _per_sample_ρ!(samples[k, :], grid, θ, U_itp, params, ρ_temp)
        end
    end

    ρ = _sum_over_ranks(ρ, comm)
    ρ ./= _sum_over_ranks(M, comm)
    ρ = (ρ .+ ρ') ./ 2

    Δx = grid[2] - grid[1]
    ρ ./= Δx

    return ρ
end

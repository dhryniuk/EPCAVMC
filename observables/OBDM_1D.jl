"""
Return ψ(R with particle `j` moved to `xp`)/ψ(R), updating only the CM term and the pairs containing `j`.
"""
function _ψ_ratio_fast(R::Vector{Float64}, j::Int, xp::Float64, θ::Vector{Float64}, U_itp::UInterp, params::Parameters)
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
        return exp(0.5 * Δlog_sq)
    end
end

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
Estimate the OBDM ρ(x, x') on `grid` from `samples` (one row per sample). With `comm`, pool the samples of
all ranks; without it (no MPI), use only the local ones. The result is symmetrised and normalised per
unit length.
"""
function full_ρ(samples::Matrix{Float64}, grid::Vector{Float64}, θ::Vector{Float64}, U_itp::UInterp, params::Parameters,
                  comm::Union{MPI.Comm, Nothing}=nothing)
    M  = size(samples, 1)
    ng = length(grid)

    ρ = zeros(Float64, ng, ng)
    ρ_temp = zeros(Float64, ng, ng)
    for k in 1:M
        R = samples[k, :]
        ρ .+= _per_sample_ρ!(R, grid, θ, U_itp, params, ρ_temp)
    end

    ρ = _sum_over_ranks(ρ, comm)
    ρ ./= _sum_over_ranks(M, comm)
    ρ = (ρ .+ ρ') ./ 2

    Δx = grid[2] - grid[1]
    ρ ./= Δx

    return ρ
end
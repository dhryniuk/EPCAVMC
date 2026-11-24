function metropolis_step_single!(X::Matrix{Float64}, X_prop::Matrix{Float64}, log_ψ::Float64, opt::Opt3D_Iso)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    δ = params.optim.step_size
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    a_s = params.system.a_s
    α, β = θ
    N = params.system.N

    k = rand(1:N)
    @inbounds @views X_prop[:, k] .= X[:, k] .+ δ .* (2 .* rand(3) .- 1)

    min_sep2 = a_s^2

    # Reject overlaps with the hard cores
    x_new = @view X_prop[:, k]
    @inbounds for j in 1:N
        if j == k; continue end
        rx = x_new[1] - X[1, j]
        ry = x_new[2] - X[2, j]
        rz = x_new[3] - X[3, j]
        r2 = rx*rx + ry*ry + rz*rz
        if r2 < min_sep2
            return 0, log_ψ
        end
    end

    # Only the CM term and the pairs containing k change
    R = zeros(Float64, 3)
    @inbounds @fastmath for i in 1:N
        @views R .+= X[:, i]
    end
    R ./= N
    R_new = copy(R)
    @inbounds R_new .+= (x_new .- X[:, k]) ./ N

    mω_ħ = 2params.system.μ * params.system.ω / params.system.ħ
    log_ψ_CM_old = -N * mω_ħ * dot(R, R)
    log_ψ_CM_new = -N * mω_ħ * dot(R_new, R_new)
    Δ_CM = log_ψ_CM_new - log_ψ_CM_old

    cutoff2 = cutoff^2
    old_pair_sum = 0.0
    new_pair_sum = 0.0

    @inbounds @fastmath for j in 1:N
        if j == k; continue end

        # Old pair (k, j)
        rx = X[1, k] - X[1, j]
        ry = X[2, k] - X[2, j]
        rz = X[3, k] - X[3, j]
        r2_old = rx*rx + ry*ry + rz*rz
        r2_old_clamped = max(r2_old, cutoff2)
        z_old = (α / a_0) * sqrt(r2_old_clamped)
        Uval_old = U_itp.U0(z_old)
        old_pair_sum += log(Uval_old * Uval_old) - (β / a_0^2) * r2_old_clamped

        # New pair (k moved, j)
        rxn = x_new[1] - X[1, j]
        ryn = x_new[2] - X[2, j]
        rzn = x_new[3] - X[3, j]
        r2_new = rxn*rxn + ryn*ryn + rzn*rzn
        r2_new_clamped = max(r2_new, cutoff2)
        z_new = (α / a_0) * sqrt(r2_new_clamped)
        Uval_new = U_itp.U0(z_new)
        new_pair_sum += log(Uval_new * Uval_new) - (β / a_0^2) * r2_new_clamped
    end

    Δ_J = new_pair_sum - old_pair_sum

    log_ratio = Δ_CM + Δ_J

    if log(rand()) < log_ratio
        @inbounds X[:, k] .= x_new
        return 1, log_ψ + log_ratio
    else
        return 0, log_ψ
    end
end
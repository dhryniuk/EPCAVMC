function _metropolis_step_single_radial_aniso!(
    X::Matrix{Float64}, X_prop::Matrix{Float64}, log_ψ::Float64,
    α::Float64, βx::Float64, βy::Float64, βz::Float64,
    opt::Opt3D_Aniso,
)
    U_itp = opt.U_itp
    params = opt.params

    N = params.system.N
    a_s = params.system.a_s
    δ = params.optim.step_size
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0
    ax, ay, az = params.system.ax, params.system.ay, params.system.az

    k = rand(1:N)
    @inbounds X_prop[1, k] = X[1, k] + δ*(2.0*rand() - 1.0)
    @inbounds X_prop[2, k] = X[2, k] + δ*(2.0*rand() - 1.0)
    @inbounds X_prop[3, k] = X[3, k] + δ*(2.0*rand() - 1.0)

    xk_new, yk_new, zk_new = X_prop[1, k], X_prop[2, k], X_prop[3, k]
    xk_old, yk_old, zk_old = X[1, k], X[2, k], X[3, k]

    # Reject overlaps with the hard cores
    @inbounds for j in 1:N
        j == k && continue
        rx = xk_new - X[1, j]
        ry = yk_new - X[2, j]
        rz = zk_new - X[3, j]
        if rx^2 + ry^2 + rz^2 < a_s^2
            return 0, log_ψ
        end
    end

    # Only the CM term and the pairs containing k change
    Rx, Ry, Rz = 0.0, 0.0, 0.0
    @inbounds for i in 1:N
        Rx += X[1, i]
        Ry += X[2, i]
        Rz += X[3, i]
    end
    Rx /= N
    Ry /= N
    Rz /= N
    Rx_new = Rx + (xk_new - xk_old)/N
    Ry_new = Ry + (yk_new - yk_old)/N
    Rz_new = Rz + (zk_new - zk_old)/N

    log_ψ_CM_old = -2N * (Rx^2/ax^2 + Ry^2/ay^2 + Rz^2/az^2)
    log_ψ_CM_new = -2N * (Rx_new^2/ax^2 + Ry_new^2/ay^2 + Rz_new^2/az^2)

    old_pair_sum = 0.0
    new_pair_sum = 0.0
    @inbounds for j in 1:N
        j == k && continue
        xj, yj, zj = X[1, j], X[2, j], X[3, j]

        rxo, ryo, rzo = xk_old - xj, yk_old - yj, zk_old - zj
        r2_old = max(rxo^2 + ryo^2 + rzo^2, cutoff^2)
        zsqrt_old = abs(α)/a_0 * sqrt(r2_old)
        decay_old = βx*rxo^2/ax^2 + βy*ryo^2/ay^2 + βz*rzo^2/az^2
        old_pair_sum += 2.0*log(abs(U_itp.U0(zsqrt_old))) - decay_old

        rxn, ryn, rzn = xk_new - xj, yk_new - yj, zk_new - zj
        r2_new = max(rxn^2 + ryn^2 + rzn^2, cutoff^2)
        zsqrt_new = abs(α)/a_0 * sqrt(r2_new)
        decay_new = βx*rxn^2/ax^2 + βy*ryn^2/ay^2 + βz*rzn^2/az^2
        new_pair_sum += 2.0*log(abs(U_itp.U0(zsqrt_new))) - decay_new
    end

    log_ratio = (log_ψ_CM_new - log_ψ_CM_old) +
                (new_pair_sum - old_pair_sum)
    if log(rand()) < log_ratio
        @inbounds X[1, k] = xk_new
        @inbounds X[2, k] = yk_new
        @inbounds X[3, k] = zk_new
        return 1, log_ψ + log_ratio
    end
    return 0, log_ψ
end

function metropolis_step_single!(X::Matrix{Float64}, X_prop::Matrix{Float64},
                                 log_ψ::Float64, opt::Opt3D_4Aniso)
    α, βx, βy, βz = _unpack_4aniso(opt.θ)
    return _metropolis_step_single_radial_aniso!(
        X, X_prop, log_ψ, α, βx, βy, βz, opt,
    )
end

function _burn_in_X_radial_aniso!(opt::Opt3D_Aniso, α::Float64)
    params = opt.params
    N = params.system.N
    cutoff = params.interp.cutoff
    a_0 = params.system.a_0

    function cubic_shell_init(n; spacing=1.0)
        X = zeros(3, n)
        count = 1
        shell = 1
        while count < n
            for x in -shell:shell, y in -shell:shell, z in -shell:shell
                max(abs(x), abs(y), abs(z)) == shell || continue
                count += 1
                X[:, count] .= spacing .* (x, y, z)
                count == n && return X
            end
            shell += 1
        end
        return X
    end

    # Start on cube shells of spacing 5a_s around the origin, so that no hard cores overlap
    X = cubic_shell_init(N; spacing=5*params.system.a_s)
    # The interpolation grid must cover every pair distance of the starting lattice
    interp_min = abs(α)*cutoff/a_0
    max_radius = maximum(sqrt.(sum(X.^2, dims=1)))
    interp_max = max(
        params.interp.interp_max,
        1.05*2.0*abs(α)/a_0*max_radius,
        1.05*params.interp.cut_r,
        1.05*interp_min,
    )
    params.interp.interp_max = interp_max
    n_interp = max(2, floor(Int, params.interp.N_interp*interp_max))
    opt.U_itp = make_U_interp_r(
        -opt.ν, 3/2, interp_min, interp_max, n_interp, params.interp.cut_r,
    )

    X_prop = zeros(size(X))
    log_ψ = log_ψ_sq(X, opt)
    nsteps = 5*params.sampler.burn_in*params.sampler.sample_every
    for _ in 1:nsteps
        _, log_ψ = metropolis_step_single!(X, X_prop, log_ψ, opt)
    end
    return X
end

function burn_in_X!(opt::Opt3D_4Aniso)
    α, _, _, _ = _unpack_4aniso(opt.θ)
    return _burn_in_X_radial_aniso!(opt, α)
end

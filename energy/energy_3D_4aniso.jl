function _local_energy_radial_aniso(X::Matrix{Float64}, α::Float64,
                                    βx::Float64, βy::Float64, βz::Float64,
                                    opt::Opt3D_Aniso)
    ν = opt.ν
    U_itp = opt.U_itp
    params = opt.params

    N = params.system.N
    μ = params.system.μ
    ħ = params.system.ħ
    ωx, ωy, ωz = params.system.ωx, params.system.ωy, params.system.ωz
    a_0 = params.system.a_0
    ax, ay, az = params.system.ax, params.system.ay, params.system.az
    cutoff = params.interp.cutoff

    # The CM sits in its exact ground state (E_CM); the trap acts on the relative motion through
    # Σ_i ½mω²r_i² = ½Nmω²R² + (mω²/2N) Σ_{i<j} r_ij², per axis
    E_CM = ħ/2 * (ωx + ωy + ωz)
    κ = α^2/a_0^2
    cx, cy, cz = βx/ax^2, βy/ay^2, βz/az^2

    # For ψ ∝ Π_{i<j} f(r_ij), with u = ∇²f/f and v = ∇f/f per pair and y_i = Σ_j ∇_i log f(r_ij):
    # T = -ħ²/(2μ) (Σ u - Σ |v|² + ½ Σ_i |y_i|²), μ = m/2 being the reduced mass
    sum_u = 0.0
    sum_v2 = 0.0
    y = zeros(Float64, 3, N)
    V_trap = 0.0

    @inbounds for i in 1:N-1, j in i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]
        r2 = rx^2 + ry^2 + rz^2
        r2_eval = max(r2, cutoff^2)
        z = κ * r2_eval
        z_sqrt = sqrt(z)

        # Exact U close to the core, where the linear interpolant is least accurate
        if z <= 10.0 * (α*cutoff/a_0)^2
            U0 = U(-ν, 1.5, z)
            U1 = U(-ν + 1, 2.5, z)
        else
            U0 = U_itp.U0(z_sqrt)
            U1 = U_itp.U1(z_sqrt)
        end
        ratio = U1/U0

        # f = U(-ν, 3/2, z) exp(-Σ_n c_n r_n²/2), z = κr²: ∂_n log f = (A - c_n) r_n with A = 2κν U1/U0, and
        # Kummer's equation gives (ν-1) U(2-ν, 7/2, z)/U0 = C, so ∇²f/f needs only U0 and U1
        A = 2.0 * κ * ν * ratio
        gx = (A - cx) * rx
        gy = (A - cy) * ry
        gz = (A - cz) * rz

        C = ((z - 1.5)*ratio - 1.0)/z
        tricomi_curvature = 4.0 * κ^2 * ν * C
        lap_over_f = (A - cx) + (A - cy) + (A - cz) +
            rx^2 * (tricomi_curvature - 4.0*κ*ν*cx*ratio + cx^2) +
            ry^2 * (tricomi_curvature - 4.0*κ*ν*cy*ratio + cy^2) +
            rz^2 * (tricomi_curvature - 4.0*κ*ν*cz*ratio + cz^2)

        sum_u += lap_over_f
        sum_v2 += gx^2 + gy^2 + gz^2

        y[1, i] += gx; y[2, i] += gy; y[3, i] += gz
        y[1, j] -= gx; y[2, j] -= gy; y[3, j] -= gz

        V_trap += μ/N * (ωx^2*rx^2 + ωy^2*ry^2 + ωz^2*rz^2)
    end

    yy = 0.0
    @inbounds for k in 1:N
        yy += y[1, k]^2 + y[2, k]^2 + y[3, k]^2
    end

    T = -ħ^2/(2μ) * (sum_u - sum_v2 + 0.5*yy)
    return T + V_trap + E_CM
end

function local_energy(X::Matrix{Float64}, opt::Opt3D_4Aniso)
    α, βx, βy, βz = _unpack_4aniso(opt.θ)
    return _local_energy_radial_aniso(X, α, βx, βy, βz, opt)
end

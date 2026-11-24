"""
Reference version of `local_energy(X, opt)` with `U` evaluated exactly; not used by the optimiser.
"""
function local_energy(X::Matrix{Float64}, opt::Opt3D_Iso, ν::Float64)
    θ = opt.θ;params = opt.params

    α, β = θ
    N = params.system.N
    μ = params.system.μ
    ħ = params.system.ħ
    ω = params.system.ω
    a_0 = params.system.a_0
    cutoff = params.interp.cutoff

    # Centre-of-mass ground-state energy
    E_CM = 1.5 * ħ * ω

    sum_u = 0.0
    sum_v2 = 0.0
    y = zeros(Float64, 3, N)
    V_trap = 0.0

    @inbounds for i = 1:N-1, j = i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]

        r2 = rx*rx + ry*ry + rz*rz
        r_raw = sqrt(r2)
        r = max(r_raw, cutoff)
        r2 = r^2
        inv_r = 1.0/r

        a = -ν
        b = 3/2
        z = α^2 * r2 / a_0^2
        
        U0  = U(a,   b,   z)
        U1  = U(a+1, b+1, z)
        U_2 = U(a+2, b+2, z)

        # Radial derivatives through dU/dz = -aU(a+1, b+1, z), with z = α²r²/a_0²
        d1rU = -α^2*2/a_0^2 * a * r * U1
        d2rU = -a * α^2*2/a_0^2 * U1 + a * (a+1) * α^4*4/a_0^4 * r2 * U_2

        expn = exp(-β/(2*a_0^2) * r2)
        f = U0 * expn
        d1rf = -β/a_0^2 * r * f + expn * d1rU
        d2rf = -β/a_0^2 * f - β/a_0^2 * r * d1rf - β/a_0^2 * r * expn * d1rU + expn * d2rU

        # 3D radial Laplacian: f'' + 2/r f'
        lap = d2rf + 2*inv_r * d1rf

        v_scalar = d1rf / f

        vx = v_scalar * rx * inv_r
        vy = v_scalar * ry * inv_r
        vz = v_scalar * rz * inv_r

        v2 = vx*vx + vy*vy + vz*vz

        u = lap / f

        sum_u += u
        sum_v2 += v2

        y[1, i] += vx;  y[2, i] += vy;  y[3, i] += vz
        y[1, j] -= vx;  y[2, j] -= vy;  y[3, j] -= vz

        V_trap += μ * ω^2 * (1.0/N) * r2
    end

    yy = 0.0
    @inbounds for k = 1:N
        yy += y[1, k]^2 + y[2, k]^2 + y[3, k]^2
    end

    T = -ħ^2/(2*μ) * (sum_u - sum_v2 + 0.5 * yy)

    return T + V_trap + E_CM
end

function local_energy(X::Matrix{Float64}, opt::Opt3D_Iso)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params

    α, β = θ
    N = params.system.N
    μ = params.system.μ
    ħ = params.system.ħ
    ω = params.system.ω
    a_0 = params.system.a_0
    cutoff = params.interp.cutoff

    # The CM sits in its exact ground state (E_CM); the trap acts on the relative motion through
    # Σ_i ½mω²r_i² = ½Nmω²R² + (mω²/2N) Σ_{i<j} r_ij²
    E_CM = 1.5 * ħ * ω

    # For ψ ∝ Π_{i<j} f(r_ij), with u = ∇²f/f and v = ∇f/f per pair and y_i = Σ_j ∇_i log f(r_ij):
    # T = -ħ²/(2μ) (Σ u - Σ |v|² + ½ Σ_i |y_i|²), μ = m/2 being the reduced mass
    sum_u = 0.0
    sum_v2 = 0.0
    y = zeros(Float64, 3, N)
    V_trap = 0.0
    a_ho = sqrt(ħ / (2μ * ω))   # single-particle oscillator length

    @inbounds for i = 1:N-1, j = i+1:N
        rx = X[1, i] - X[1, j]
        ry = X[2, i] - X[2, j]
        rz = X[3, i] - X[3, j]

        r2 = rx*rx + ry*ry + rz*rz
        r_raw = sqrt(r2)
        r = max(r_raw, cutoff)
        r2 = r^2
        inv_r = 1.0/r

        a = -ν
        b = 3/2
        z = α^2 * r2 / a_0^2
        
        # Exact U close to the core, where the linear interpolant is least accurate
        if r2 < 10*cutoff*a_ho
            U0  = U(a,   b,   z)
            U1  = U(a+1, b+1, z)
        else
            U0 = U_itp.U0(sqrt(z))
            U1 = U_itp.U1(sqrt(z))
        end

        # Radial derivatives through dU/dz = -aU(a+1, b+1, z), with z = α²r²/a_0²; Kummer's equation
        # z U'' + (b - z) U' - aU = 0 removes U(a+2, b+2, z) from d²U/dr²
        d1rU = -α^2*2/a_0^2 * a * r * U1
        d2rU = 4*(α^2/a_0^2)*a * U0 + 2*(α^2/a_0^2)*a * (2*b - 2*z - 1) * U1

        expn = exp(-β/(2*a_0^2) * r2)
        f = U0 * expn
        d1rf = -β/a_0^2 * r * f + expn * d1rU
        d2rf = -β/a_0^2 * f - β/a_0^2 * r * d1rf - β/a_0^2 * r * expn * d1rU + expn * d2rU

        # 3D radial Laplacian: f'' + 2/r f'
        lap = d2rf + 2*inv_r * d1rf

        v_scalar = d1rf / f

        vx = v_scalar * rx * inv_r
        vy = v_scalar * ry * inv_r
        vz = v_scalar * rz * inv_r

        v2 = vx*vx + vy*vy + vz*vz

        u = lap / f

        sum_u += u
        sum_v2 += v2

        y[1, i] += vx;  y[2, i] += vy;  y[3, i] += vz
        y[1, j] -= vx;  y[2, j] -= vy;  y[3, j] -= vz

        V_trap += μ * ω^2 * (1.0/N) * r2
    end

    yy = 0.0
    @inbounds for k = 1:N
        yy += y[1, k]^2 + y[2, k]^2 + y[3, k]^2
    end

    T = -ħ^2/(2*μ) * (sum_u - sum_v2 + 0.5 * yy)

    return T + V_trap + E_CM
end
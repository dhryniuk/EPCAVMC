"""
Reference version of `local_energy(X, opt)` with `U` evaluated exactly; not used by the optimiser.
"""
function local_energy(X::Vector{Float64}, opt::Opt1D, ν::Float64)
    θ = opt.θ; params = opt.params

    α, β = θ
    N = params.system.N
    μ = params.system.μ
    ħ = params.system.ħ
    ω = params.system.ω
    a_0 = params.system.a_0
    cutoff = params.interp.cutoff

    # Centre-of-mass ground-state energy
    E_CM = 0.5*ħ*ω

    sum_u = 0.0
    sum_v2 = 0.0
    y = zeros(Float64, N)
    V_trap = 0.0

    @inbounds for i=1:N-1, j=i+1:N
        r_raw = (X[i] - X[j])
        r_sign = r_raw == 0.0 ? 1.0 : sign(r_raw)
        r_mag = max(abs(r_raw), cutoff)
        r = r_sign * r_mag

        a = -ν
        b = 1/2
        z = α^2 * r^2 / a_0^2

        U0 = U(a, b, z)
        U1 = U(a + 1, b + 1, z)

        # Derivatives with respect to the signed separation r = x_i - x_j
        d1rU = -α^2*2/a_0^2 * a * r * U1
        d2rU = 4*(α^2/a_0^2) * a * (U0 - z * U1)

        f = U0 * exp(-β/(2*a_0^2) * r^2)
        d1rf = -β/a_0^2 * r * f + exp(-β/(2*a_0^2) * r^2) * d1rU
        d2rf = -β/a_0^2 * f - β/a_0^2 * r * d1rf - β/a_0^2 * r * exp(-β/(2*a_0^2) * r^2) * d1rU + exp(-β/(2*a_0^2) * r^2) * d2rU

        v = d1rf / f
        u = d2rf / f
        sum_u += u
        sum_v2 += v*v
        y[i] += v
        y[j] -= v

        V_trap += μ*ω^2 * 1.0/N * r^2
    end

    yy = dot(y, y)
    T = -ħ^2/(2*μ) * (sum_u - sum_v2 + 0.5 * yy)

    return T + V_trap + E_CM
end

"""
Return the local energy Hψ/ψ at `X`: the total energy, not per particle.
"""
function local_energy(X::Vector{Float64}, opt::Opt1D)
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
    E_CM = 0.5*ħ*ω

    # For ψ ∝ Π_{i<j} f(r_ij), with u = ∇²f/f and v = ∇f/f per pair and y_i = Σ_j ∇_i log f(r_ij):
    # T = -ħ²/(2μ) (Σ u - Σ |v|² + ½ Σ_i |y_i|²), μ = m/2 being the reduced mass
    sum_u = 0.0
    sum_v2 = 0.0
    y = zeros(Float64, N)
    V_trap = 0.0

    @fastmath @inbounds for i=1:N-1, j=i+1:N
        r_raw = (X[i] - X[j])
        r_sign = r_raw == 0.0 ? 1.0 : sign(r_raw)
        r_mag = max(abs(r_raw), cutoff) + eps()
        r = r_sign * r_mag

        a = -ν
        b = 1/2
        z_sqrt = α * r_mag / a_0
        z = z_sqrt^2

        U0 = U_itp.U0(sqrt(z))
        U1 = U_itp.U1(sqrt(z))

        # Derivatives with respect to the signed separation r = x_i - x_j; Kummer's equation
        # z U'' + (b - z) U' - aU = 0 removes U(a+2, b+2, z) from d²U/dr²
        d1rU = -α^2*2/a_0^2 * a * r * U1
        d2rU = 4*(α^2/a_0^2)*a * U0 + 2*(α^2/a_0^2)*a * (2*b - 2*z - 1) * U1

        f = U0 * exp(-β/(2*a_0^2) * r^2)
        d1rf = -β/a_0^2 * r * f + exp(-β/(2*a_0^2) * r^2) * d1rU
        d2rf = -β/a_0^2 * f - β/a_0^2 * r * d1rf - β/a_0^2 * r * exp(-β/(2*a_0^2) * r^2) * d1rU + exp(-β/(2*a_0^2) * r^2) * d2rU

        v = d1rf / f
        u = d2rf / f
        sum_u += u
        sum_v2 += v*v
        y[i] += v
        y[j] -= v

        V_trap += μ*ω^2 * 1.0/N * r^2 
    end

    yy = dot(y, y)
    T = -ħ^2/(2*μ) * (sum_u - sum_v2 + 0.5 * yy)

    return T + V_trap + E_CM
end
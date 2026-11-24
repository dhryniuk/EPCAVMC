"""
Return Tricomi's confluent hypergeometric function U(a, b, z); `a` may be complex (complex-step ∂U/∂a).
"""
function U(a::Number, b::Float64, z::Float64)
    return HypergeometricFunctions.U(a, b, z)
end

"""
Linear interpolants on a grid in `x = √z` for fixed `a = -ν` and `b`: `U0(x) = U(a, b, x²)`,
`U1(x) = U(a+1, b+1, x²)` and `Uim(x) = Im U(a + ih, b, x²) ≈ h ∂U/∂a` with the complex step
`h = 1e-8`, so `Uim` must be divided by `h`.
"""
mutable struct UInterp{T}
    U0::T
    U1::T
    Uim::T
end

export make_U_interp_r

"""
Build the `UInterp` of `U(a, b, z)` on `Nr` uniform points `rmin ≤ √z ≤ rmax`; the trial states use
`√z = α r/a_0`. With `cut_r`, the interpolants are zero for `√z ≤ cut_r`, inside the hard-sphere core.
"""
function make_U_interp_r(a::Float64, b::Float64, rmin::Float64, rmax::Float64, Nr::Int64)
    rs = collect(range(rmin, stop=rmax, length=Nr))    # uniform grid in √z
    zs = rs .^ 2

    U0s  = Array{Float64}(undef, Nr)
    U1s  = Array{Float64}(undef, Nr)
    Uims = Array{Float64}(undef, Nr)
    
    h = 1e-8
    for i in eachindex(zs)
        z = zs[i]
        U0s[i]  = real(U(a, b, z))
        U1s[i]  = real(U(a+1, b+1, z))
        Uims[i] = imag(U(a+1im*h, b, z))
    end
    
    itp0_on = interpolate(U0s, BSpline(Linear()), OnGrid())
    itp1_on = interpolate(U1s, BSpline(Linear()), OnGrid())
    itpim_on = interpolate(Uims, BSpline(Linear()), OnGrid())

    r_scale = range(rmin, stop=rmax, length=Nr)
    itp0  = scale(itp0_on, r_scale)
    itp1  = scale(itp1_on, r_scale)
    itpim = scale(itpim_on, r_scale)
    
    return UInterp(itp0, itp1, itpim)
end

function make_U_interp_r(a::Float64, b::Float64, rmin::Float64, rmax::Float64, Nr::Int64, cut_r::Float64)
    @assert Nr ≥ 2 "Nr must be ≥ 2"
    rs = collect(range(rmin, stop=rmax, length=Nr))    # uniform grid in √z
    zs = rs .^ 2

    U0s  = Array{Float64}(undef, Nr)
    U1s  = Array{Float64}(undef, Nr)
    Uims = Array{Float64}(undef, Nr)

    cut_z = cut_r^2
    h = 1e-8
    for i in eachindex(zs)
        z = zs[i]
        if z <= cut_z
            U0s[i]  = 0.0
            U1s[i]  = 0.0
            Uims[i] = 0.0
        else
            U0s[i]  = real(U(a, b, z))
            U1s[i]  = real(U(a+1, b+1, z))
            Uims[i] = imag(U(a+1im*h, b, z))
        end
    end

    itp0_on = interpolate(U0s, BSpline(Linear()), OnGrid())
    itp1_on = interpolate(U1s, BSpline(Linear()), OnGrid())
    itpim_on = interpolate(Uims, BSpline(Linear()), OnGrid())

    r_scale = range(rmin, stop=rmax, length=Nr)
    itp0  = scale(itp0_on,  r_scale)
    itp1  = scale(itp1_on,  r_scale)
    itpim = scale(itpim_on, r_scale)

    return UInterp(itp0, itp1, itpim)
end

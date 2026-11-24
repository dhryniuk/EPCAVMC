export SystemParams, SamplerParams, OptimParams, InterpParams, AuxParams, Parameters


mutable struct SystemParams
    N::Int64
    a_s::Float64  # hard-sphere radius (3D)
    g::Float64    # contact coupling (1D)
    ħ::Float64
    μ::Float64    # reduced mass m/2
    
    ω::Float64
    a_0::Float64  # relative-motion oscillator length √(ħ/μω) (RMS of ax, ay, az if anisotropic)

    ωx::Float64
    ωy::Float64
    ωz::Float64

    ax::Float64   # relative-motion oscillator lengths √(ħ/μω_n)
    ay::Float64
    az::Float64
end 

mutable struct SamplerParams
    M::Int64                 # samples per rank
    sample_every::Int64      # single-particle moves between samples
    max_sample_every::Int64
    burn_in::Int64           # in units of sample_every
end

mutable struct OptimParams
    step_size::Float64  # Metropolis proposal width
    η::Float64          # SR learning rate, for the energy gradient in units of ħω
    λ::Float64          # SR regularisation of S
    ν_guess::Float64    # start of the next root search for ν
    num_iters::Int64
    iter::Int64         # next iteration to run
end

mutable struct InterpParams
    cutoff::Float64      # pairs closer than this are evaluated at this distance
    interp_max::Float64  # upper end of the U interpolation grid in √z = αr/a_0
    N_interp::Int64      # grid points per unit of √z
    cut_r::Float64       # √z at the hard-sphere contact; U is zero below it
end

mutable struct AuxParams
    τ_0::Float64        # target autocorrelation time when adapting sample_every
    θ_diff::Float64     # last accepted |Δθ|, to reject outlier SR steps
    U1_z_s::Float64     # U(1-ν, 5/2, z_s) at the contact point, for ∂ν/∂α
    grid_points::Int64  # OBDM grid: points per side of x = 0 (1D), radial shells (3D)
end

mutable struct Parameters
    system::SystemParams
    sampler::SamplerParams
    optim::OptimParams
    interp::InterpParams
    aux::AuxParams
end

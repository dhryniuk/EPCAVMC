# VMC optimisation + measurement for N hard-sphere bosons in an anisotropic 3D harmonic trap.
#
# Usage:  mpiexec -n <nprocs> julia 3D_gas_aniso.jl [params.toml] [N] [a_s]
#
# N and a_s default to the [system] table of the TOML file (default: params_3D_aniso.toml next
# to this script). The top-level `ansatz` key selects the trial wavefunction:
#   "3aniso": θ = [α, β⊥, β_z]       (axial trap, requires omegax = omegay)
#   "4aniso": θ = [α, β_x, β_y, β_z]
# Results go to ./vmc_3D_<ansatz>_N<N>_as<a_s>_omegaz<ωz>/. If that directory already exists,
# the optimisation restarts from the last completed iteration, using the parameters stored in its
# HDF5 file.

include("../EPCAVMC.jl")
using .EPCAVMC
using MPI, HDF5, Plots, TOML

mpi_cache = set_mpi()

config_file = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "params_3D_aniso.toml")
cfg = TOML.parsefile(config_file)


### --- SET PARAMETERS --- ###

ansatz = cfg["ansatz"]

# --- System ---
N   = length(ARGS) >= 2 ? parse(Int64,   ARGS[2]) : cfg["system"]["N"]
a_s = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : Float64(cfg["system"]["a_s"])
ω   = cfg["system"]["omega"]
ωx  = cfg["system"]["omegax"]
ωy  = cfg["system"]["omegay"]
ωz  = cfg["system"]["omegaz"]
ħ   = cfg["system"]["h_bar"]
μ   = cfg["system"]["mu"]

ax  = sqrt(ħ / (μ * ωx))
ay  = sqrt(ħ / (μ * ωy))
az  = sqrt(ħ / (μ * ωz))
a_0 = sqrt((ax^2 + ay^2 + az^2)/3)
a_ho = sqrt(ħ / (2μ * ω))    # single-particle oscillator length at the reference ω, m = 2μ

# --- Sampler ---
M                = cfg["sampler"]["M"]
sample_every     = cfg["sampler"]["sample_every"]
max_sample_every = cfg["sampler"]["max_sample_every"]
burn_in          = cfg["sampler"]["burn_in"]

# --- Optim ---
step_size = cfg["optim"]["step_size"]
η         = cfg["optim"]["eta"]
λ         = cfg["optim"]["lambda"]
ν_guess   = cfg["optim"]["nu_guess"] * a_s / a_ho
num_iters = cfg["optim"]["num_iters"]

# --- Interp ---
cutoff     = cfg["interp"]["cutoff"]
interp_max = cfg["interp"]["interp_max"]
N_interp   = cfg["interp"]["N_interp"]

# --- Aux ---
τ_0         = cfg["aux"]["tau_0"]
grid_points = cfg["aux"]["grid_points"]

# --- Measurement ---
M_factor = cfg["measure"]["M_factor"]
nbins    = cfg["measure"]["nbins"]

params = Parameters(
    SystemParams(
        N, a_s, 0.0, ħ, μ,
        ω, a_0,
        ωx, ωy, ωz,
        ax, ay, az
    ),
    SamplerParams(
        M, sample_every, max_sample_every, burn_in
    ),
    OptimParams(
        step_size, η, λ,
        ν_guess, num_iters, 1
    ),
    InterpParams(
        cutoff, interp_max, N_interp, 0.0
    ),
    AuxParams(
        τ_0, 100.0, 0.0, grid_points
    )
)


### --- START FRESH OR RESTART --- ###

if ansatz == "3aniso"
    θ_init = [1.0, 2.0/N, 2.0/N]
    OptType = Opt3D_3Aniso
elseif ansatz == "4aniso"
    θ_init = [1.0, 2.0/N, 2.0/N, 2.0/N]
    OptType = Opt3D_4Aniso
else
    error("Unknown ansatz \"$ansatz\"; use \"3aniso\" or \"4aniso\".")
end
θ      = copy(θ_init)
iter   = 1
X_last = nothing

# The ansatz is part of the name, so a restart never mixes parameterisations
filename = "vmc_3D_$(ansatz)_N$(N)_as$(a_s)_omegaz$(ωz)"

# Only rank 0 makes the filesystem decision
restart = MPI.Bcast(mpi_cache.rank == 0 && isdir(filename), 0, mpi_cache.comm)
if mpi_cache.rank == 0 && !restart
    mkdir(filename)
end
MPI.Barrier(mpi_cache.comm)
cd(filename)

if restart
    data   = read_optimization_data(filename)
    params = data.params
    params.optim.ν_guess = ν_guess      # not stored in the HDF5 file
    iter   = params.optim.iter
    if iter > 1
        θ      = vec(data.iterations["theta"][iter-1, :])
        X_last = data.X_init
        length(θ) == length(θ_init) || error("Restart file does not contain $(length(θ_init)) parameters.")
        mpi_cache.rank == 0 && println("Restarting from iteration ", iter-1, ", θ = ", θ)
    else
        mpi_cache.rank == 0 && println("No completed iterations found, starting fresh.")
    end
elseif mpi_cache.rank == 0
    prepare_optimization_data(filename, num_iters, params, mpi_cache; nparams=length(θ_init))
end
MPI.Barrier(mpi_cache.comm)


### --- OPTIMISATION --- ###

U_itp = make_U_interp_r(0.0, 0.0, 1.0, 2.0, 2)   # placeholder, rebuilt for the current ν before use
opt = OptType(θ, params, mpi_cache, 0.0, U_itp, X_last)

@time optimize!(opt, filename, iter)


### --- MEASUREMENT --- ###

if mpi_cache.rank == 0
    prepare_measurement_data(filename; bins=nbins)
end

# Every rank keeps its own samples, shape (M, 3, N); the energy is pooled over all ranks
opt.params.sampler.M = M_factor * opt.params.sampler.M
@time E_avg, E_std, X_samples, E_samples = sample_ground_state!(opt)

mpi_cache.rank == 0 && println("Energy: ", E_avg/N, " ± ", E_std/N)

# Densities in the transverse plane (ρ = √(x²+y²)) and along the axis (|z|)
(ρ_centers, ρ_density), (z_centers, z_density) =
    condensate_hist_anisotropic(X_samples, mpi_cache.comm; normalize=true, nbins=nbins)

if mpi_cache.rank == 0
    (pair_ρ_centers, pair_ρ_density), (pair_z_centers, pair_z_density) =
        pairdistance_hist_anisotropic(X_samples; normalize=true, nbins=nbins)

    p = plot(ρ_centers, ρ_density .* 2π .* ρ_centers,
        label="ρ", xlabel="ρ", ylabel="2πρ n₀(ρ)", title="Condensate Radial Distribution")
    savefig(p, "condensate_hist_rho.png")

    p = plot(z_centers, z_density,
        label="|z|", xlabel="|z|", ylabel="n₀(z)", title="Condensate Axial Distribution")
    savefig(p, "condensate_hist_z.png")

    p = plot(pair_ρ_centers, pair_ρ_density .* 2π .* pair_ρ_centers,
        label="P(ρ)", xlabel="ρ", ylabel="2πρ P(ρ)", title="Pair Distance Radial Distribution")
    savefig(p, "pairdistance_hist_rho.png")

    p = plot(pair_z_centers, pair_z_density,
        label="P(z)", xlabel="|z|", ylabel="P(z)", title="Pair Distance Axial Distribution")
    savefig(p, "pairdistance_hist_z.png")

    h5open("measurement_$filename.h5", "r+") do fid
        write(fid["measurements/E_avg"], E_avg)
        write(fid["measurements/E_std"], E_std)

        fid["histograms/r_n"][:] = ρ_centers
        fid["histograms/n"][:]   = ρ_density
        fid["histograms/r_P"][:] = pair_ρ_centers
        fid["histograms/P"][:]   = pair_ρ_density

        fid["histograms/r_n_z"][:] = z_centers
        fid["histograms/n_z"][:]   = z_density
        fid["histograms/r_P_z"][:] = pair_z_centers
        fid["histograms/P_z"][:]   = pair_z_density
    end
end

MPI.Finalize()

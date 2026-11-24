# VMC optimisation + measurement for N hard-sphere bosons in an isotropic 3D harmonic trap.
#
# Usage:  mpiexec -n <nprocs> julia 3D_gas_iso.jl [params.toml] [N] [a_s]
#
# N and a_s default to the [system] table of the TOML file (default: params_3D_iso.toml next to
# this script). Results go to ./vmc_3D_N<N>_as<a_s>/. If that directory already exists, the
# optimisation restarts from the last completed iteration, using the parameters stored in its
# HDF5 file.

include("../EPCAVMC.jl")
using .EPCAVMC
using MPI, HDF5, Plots, TOML

mpi_cache = set_mpi()

config_file = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "params_3D_iso.toml")
cfg = TOML.parsefile(config_file)


### --- SET PARAMETERS --- ###

# --- System ---
N   = length(ARGS) >= 2 ? parse(Int64,   ARGS[2]) : cfg["system"]["N"]
a_s = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : Float64(cfg["system"]["a_s"])
ω   = cfg["system"]["omega"]
ħ   = cfg["system"]["h_bar"]
μ   = cfg["system"]["mu"]

a_ho = sqrt(ħ / (2μ * ω))    # single-particle oscillator length, m = 2μ
a_0  = sqrt(ħ / (μ * ω))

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
M_factor        = cfg["measure"]["M_factor"]
nbins           = cfg["measure"]["nbins"]
lmax            = cfg["measure"]["lmax"]
angular_samples = cfg["measure"]["angular_samples"]
histograms      = get(cfg["measure"], "histograms", true)   # memory grows as N² (pairs) and N³ (triplets)
plots           = get(cfg["measure"], "plots", true)

params = Parameters(
    SystemParams(
        N, a_s, 0.0, ħ, μ,
        ω, a_0,
        ω, ω, ω,
        a_0, a_0, a_0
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

# θ = [α, β]
θ_init = [0.8, 2.0/N]
θ      = copy(θ_init)
iter   = 1
X_last = nothing

filename = "vmc_3D_N$(N)_as$(a_s)"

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
opt = Opt3D_Iso(θ, params, mpi_cache, 0.0, U_itp, X_last)

@time optimize!(opt, filename, iter)


### --- MEASUREMENT --- ###

if mpi_cache.rank == 0
    prepare_measurement_data(filename; bins=nbins)
end

# Every rank keeps its own samples, shape (M, 3, N); the energy is pooled over all ranks
opt.params.sampler.M = M_factor * opt.params.sampler.M
@time E_avg, E_std, X_samples, E_samples = sample_ground_state!(opt)

mpi_cache.rank == 0 && println("Energy: ", E_avg/N, " ± ", E_std/N)

# Partial-wave OBDM on radial shells spanning all sampled positions
r_max  = MPI.Allreduce(maximum(sqrt.(sum(X_samples.^2, dims=2))), MPI.MAX, mpi_cache.comm)
r_grid = radial_shell_grid(r_max, grid_points)

@time obdm = full_ρ_3D(X_samples, r_grid, opt; lmax=lmax, angular_samples=angular_samples)

if histograms
    @time r_n, n = condensate_hist(X_samples, mpi_cache.comm; nbins=nbins, normalize=true)
end

if mpi_cache.rank == 0
    if histograms
        @time r_P, P = pairdistance_hist(X_samples; nbins=nbins, normalize=true)
        # The hyperradius needs at least three particles
        if N >= 3
            @time r_R, R = hyperradius_hist(X_samples; nbins=nbins, normalize=true)
        end

        if plots
            p = plot(r_n, n .* 4π .* r_n.^2, label="condensate", xlabel="radial distance r", ylabel="4πr² n(r)", lw=2)
            savefig(p, "condensate_hist.png")

            p = plot(r_P, P, label="P(r) correlated", xlabel="pair distance r", ylabel="P(r)", lw=2)
            savefig(p, "pairdistance_hist.png")

            if N >= 3
                p = plot(r_R, R, label="P(R_H) correlated", xlabel="hyperradius R", ylabel="P(R_H)", lw=2)
                savefig(p, "hyperradius_hist.png")
            end
        end
    end

    if plots
        h = heatmap(obdm.ρ_l[:, :, 1], title="OBDM, l = 0 block")
        savefig(h, "OBDM_heatmap.png")
    end

    # Natural-orbital occupations and entropies
    spectrum = partial_wave_spectrum_3D(obdm)
    obs      = partial_wave_observables_3D(spectrum, N)

    println("OBDM trace / N = ", obs.trace_fraction)
    println("Condensate fraction = ", obs.condensate_fraction)
    println("Entropies: S2=$(obs.S2), SvN=$(obs.S1), K=$(obs.K), depletion=$(obs.depletion)")

    # Condensate wavefunction: dominant l = 0 natural orbital, normalised as ∫|φ₀|² d³r = 1
    V    = obdm.shell_volumes
    φ0 = abs.(spectrum.eigenvectors_by_l[1][:, end])
    φ0 ./= sqrt(sum(abs2.(φ0) .* V))

    # Non-interacting 3D SHO ground state
    φ_SHO = @. (π * a_ho^2)^(-3/4) * exp(-r_grid^2 / (2 * a_ho^2))
    φ_SHO ./= sqrt(sum(abs2.(φ_SHO) .* V))

    if plots
        p1 = plot(r_grid, φ0,
            label="φ₀(r) from OBDM",
            xlabel="r", ylabel="φ(r)",
            title="Condensate Wavefunction, N=$(N), a_s=$(a_s)",
            lw=2)
        plot!(p1, r_grid, φ_SHO,
            label="SHO ground state",
            lw=2, ls=:dash, color=:red)
        savefig(p1, "condensate_wavefunction.png")

        radial_density_OBDM = @. 4π * r_grid^2 * abs2(φ0)
        radial_density_SHO  = @. 4π * r_grid^2 * abs2(φ_SHO)

        p2 = plot(r_grid, radial_density_OBDM,
            label="4πr²|φ₀|² from OBDM",
            xlabel="r", ylabel="Radial density",
            title="Radial Probability Distribution, N=$(N), a_s=$(a_s)",
            lw=2, fill=(0, 0.3, :blue))
        plot!(p2, r_grid, radial_density_SHO,
            label="4πr²|φ_SHO|²",
            lw=2, ls=:dash, color=:red, fill=(0, 0.2, :red))
        savefig(p2, "density_comparison.png")
    end

    fidelity = sum(φ0 .* φ_SHO .* V)^2
    println("Fidelity |⟨ψ_VMC|ψ_SHO⟩|² = $(fidelity)")

    h5open("measurement_$filename.h5", "r+") do fid
        if histograms
            fid["histograms/r_n"][:] = r_n
            fid["histograms/n"][:]   = n
            fid["histograms/r_P"][:] = r_P
            fid["histograms/P"][:]   = P
            if N >= 3
                fid["histograms/r_R"][:] = r_R
                fid["histograms/R"][:]   = R
            end
        end

        write(fid["measurements/E_avg"], E_avg)
        write(fid["measurements/E_std"], E_std)
        write(fid["measurements/SvN"], obs.S1)
        write(fid["measurements/S2"], obs.S2)
        write(fid["measurements/K"], obs.K)
        write(fid["measurements/depletion"], obs.depletion)
        write(fid["measurements/fidelity"], fidelity)

        # OBDM (written dynamically — size depends on grid and lmax)
        fid["obdm/grid"]             = r_grid
        fid["obdm/shell_volumes"]    = V
        fid["obdm/rho_l"]            = obdm.ρ_l
        fid["obdm/eigenvalues_by_l"] = spectrum.eigenvalues_by_l
        fid["obdm/occupations"]      = obs.occupations
        fid["obdm/trace_fraction"]   = obs.trace_fraction

        # Wavefunction
        fid["wavefunction/grid"]           = r_grid
        fid["wavefunction/condensate_wf"]  = φ0
        fid["wavefunction/exact_gaussian"] = φ_SHO
    end
end

MPI.Finalize()

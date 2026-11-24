# VMC optimisation + measurement for N bosons in a 1D harmonic trap with contact interaction g.
#
# Usage:  mpiexec -n <nprocs> julia 1D_gas.jl [params.toml] [N] [g]
#
# N and g default to the [system] table of the TOML file (default: params_1D.toml next to this
# script). Results go to ./vmc_1D_N<N>_g<g>/. If that directory already exists, the optimisation
# restarts from the last completed iteration, using the parameters stored in its HDF5 file.

include("../EPCAVMC.jl")
using .EPCAVMC
using MPI, HDF5, Plots, LinearAlgebra, TOML

mpi_cache = set_mpi()

config_file = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "params_1D.toml")
cfg = TOML.parsefile(config_file)


### --- SET PARAMETERS --- ###

# --- System ---
N = length(ARGS) >= 2 ? parse(Int64,   ARGS[2]) : cfg["system"]["N"]
g = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : Float64(cfg["system"]["g"])
ω = cfg["system"]["omega"]
ħ = cfg["system"]["h_bar"]
μ = cfg["system"]["mu"]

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
ν_guess   = cfg["optim"]["nu_guess"] * g / (ħ * ω * a_ho)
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
g2_max   = cfg["measure"]["g2_max"]

params = Parameters(
    SystemParams(
        N, 0.0, g, ħ, μ,
        ω, a_0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0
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
θ_init = [1.0, 2.0/N]
θ      = copy(θ_init)
iter   = 1
X_last = nothing

filename = "vmc_1D_N$(N)_g$(g)"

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
opt = Opt1D(θ, params, mpi_cache, 0.0, U_itp, X_last)

optimize!(opt, filename, iter)


### --- MEASUREMENT --- ###

if mpi_cache.rank == 0
    prepare_measurement_data(filename; bins=nbins)
end

# Every rank keeps its own samples (continuing from its own walkers); the energy is pooled over all ranks
opt.params.sampler.M = M_factor * opt.params.sampler.M
@time E_avg, E_std, X_samples, E_samples = sample_ground_state!(opt)

mpi_cache.rank == 0 && println("Energy: ", E_avg/N, " ± ", E_std/N)

# OBDM grid
x_max  = MPI.Allreduce(maximum(abs.(X_samples)), MPI.MAX, mpi_cache.comm)
dx     = x_max / grid_points
x_grid = collect(-x_max : dx : x_max)

@time ρ = full_ρ(X_samples, x_grid, opt.θ, opt.U_itp, opt.params, mpi_cache.comm)
ρ_normalized = ρ .* dx ./ N

@time r_n, n = condensate_hist(X_samples, mpi_cache.comm; nbins=nbins, normalize=true)

if mpi_cache.rank == 0
    @time r_P, P = pairdistance_hist(X_samples; nbins=nbins, normalize=true)

    p = plot(r_n, n, label="condensate", xlabel="radial distance r", ylabel="n(r)", lw=2)
    savefig(p, "condensate_hist.png")

    p = plot(r_P, P, label="P(r) correlated", xlabel="pair distance r", ylabel="P(r)", lw=2)
    savefig(p, "pairdistance_hist.png")

    # The hyperradius needs at least three particles
    if N >= 3
        @time r_R, R = hyperradius_hist(X_samples; nbins=nbins, normalize=true)
        p = plot(r_R, R, label="P(R_H) correlated", xlabel="hyperradius R", ylabel="P(R_H)", lw=2)
        savefig(p, "hyperradius_hist.png")
    end

    p = heatmap(ρ_normalized)
    savefig(p, "OBDM_heatmap.png")

    # OBDM eigendecomposition (eigen returns ascending order, so the last mode is the condensate)
    eigenvalues, eigenvectors = eigen(Symmetric(ρ_normalized))

    entropies = entropies_from_eigs(eigenvalues)
    println("Entropies: S2=$(entropies.S2), T=$(entropies.T), SvN=$(entropies.SvN), K=$(entropies.K), depletion=$(entropies.depletion)")

    eig_norm       = max.(eigenvalues, 0.0) ./ sum(max.(eigenvalues, 0.0))
    condensate_occ = eig_norm[end]
    println("Condensate occupation: n0 = $(condensate_occ * N), fraction = $(condensate_occ)")

    # Condensate wavefunction, normalised so that ∫|ψ|² dx = 1 and positive at the centre
    condensate_wf = eigenvectors[:, end]
    condensate_wf = condensate_wf ./ sqrt(sum(abs2.(condensate_wf)) * dx)
    if condensate_wf[argmin(abs.(x_grid))] < 0
        condensate_wf .*= -1
    end

    # Non-interacting harmonic oscillator ground state
    exact_gaussian = @. (π * a_ho^2)^(-1/4) * exp(-x_grid^2 / (2 * a_ho^2))

    # Single-particle density ρ(x,x) (diagonal of the OBDM), normalised to 1
    diagonal_ρ      = diag(ρ_normalized)
    diagonal_ρ_norm = diagonal_ρ ./ (sum(diagonal_ρ) * dx)

    p_wf = plot(x_grid, condensate_wf,
        label  = "Condensate ψ₀ (VMC)",
        lw     = 2,
        color  = :blue,
        xlabel = "x",
        ylabel = "ψ(x)",
        title  = "Condensate Wavefunction vs Exact, N=$(N), g = $(g)",
        legend = :topright)
    plot!(p_wf, x_grid, exact_gaussian,
        label  = "Non-interacting (Gaussian)",
        lw     = 2,
        ls     = :dash,
        color  = :red)
    plot!(p_wf, x_grid, sqrt.(abs.(diagonal_ρ_norm)),
        label  = "√ρ(x,x) (diagonal OBDM)",
        lw     = 1.5,
        ls     = :dot,
        color  = :green)
    savefig(p_wf, "condensate_wavefunction.png")

    p_dens = plot(x_grid, abs2.(condensate_wf),
        label  = "|ψ₀|² VMC",
        lw     = 2,
        color  = :blue,
        xlabel = "x",
        ylabel = "|ψ(x)|²",
        title  = "Density Profile Comparison, N=$(N), g = $(g)",
        legend = :topright)
    plot!(p_dens, x_grid, abs2.(exact_gaussian),
        label  = "|ψ₀|² Gaussian (non-int.)",
        lw     = 2,
        ls     = :dash,
        color  = :red)
    plot!(p_dens, x_grid, diagonal_ρ_norm,
        label  = "ρ(x,x) / N (OBDM diagonal)",
        lw     = 1.5,
        ls     = :dot,
        color  = :green)
    savefig(p_dens, "density_comparison.png")

    fidelity = abs(dot(condensate_wf, exact_gaussian) * dx)^2
    println("Fidelity |⟨ψ_VMC|ψ_Gaussian⟩|² = $(fidelity)")

    R_centers, r_centers, g2 = g2_hist_abs_Rr_limited(X_samples; nbins_R=20, nbins_r=20, nbins_x=100, R_max=g2_max, r_max=g2_max)

    p = surface(R_centers, r_centers, g2,
        xlabel="r", ylabel="R", zlabel="g₂",
        title="g₂(R, r), g=$(g)",
        color=:viridis,
        camera=(20, 30),
        dpi=600,
        legend=false
    )
    savefig(p, "g2.png")

    h5open("measurement_$filename.h5", "r+") do fid
        fid["histograms/r_n"][:] = r_n
        fid["histograms/n"][:]   = n
        fid["histograms/r_P"][:] = r_P
        fid["histograms/P"][:]   = P
        if N >= 3
            fid["histograms/r_R"][:] = r_R
            fid["histograms/R"][:]   = R
        end

        write(fid["measurements/E_avg"], E_avg)
        write(fid["measurements/E_std"], E_std)
        write(fid["measurements/SvN"], entropies.SvN)
        write(fid["measurements/S2"], entropies.S2)
        write(fid["measurements/K"], entropies.K)
        write(fid["measurements/depletion"], entropies.depletion)
        write(fid["measurements/fidelity"], fidelity)

        # OBDM (written dynamically — size depends on grid)
        fid["obdm/grid"]        = x_grid
        fid["obdm/rho"]         = ρ_normalized
        fid["obdm/diagonal"]    = diagonal_ρ_norm
        fid["obdm/eigenvalues"] = eigenvalues

        # Wavefunction
        fid["wavefunction/grid"]           = x_grid
        fid["wavefunction/condensate_wf"]  = condensate_wf
        fid["wavefunction/sqrt_rho_diag"]  = sqrt.(abs.(diagonal_ρ_norm))
        fid["wavefunction/exact_gaussian"] = exact_gaussian

        # g₂ correlations
        fid["correlations/R_centers"] = R_centers
        fid["correlations/r_centers"] = r_centers
        fid["correlations/g2"]        = g2
    end
end

MPI.Finalize()

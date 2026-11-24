export prepare_optimization_data, prepare_measurement_data, read_optimization_data, read_measurement_data, setup_run

function prepare_optimization_data(filename::String, num_iters::Int, params::Parameters, mpi_cache::MPI_cache; nparams::Int=2)
    nparams > 0 || throw(ArgumentError("nparams must be positive"))
    h5open("optimization_$filename.h5", "w") do fid
        g = create_group(fid, "iterations")
        create_dataset(g, "theta", datatype(Float64), (num_iters, nparams))
        create_dataset(g, "E_avg", datatype(Float64), (num_iters,))
        create_dataset(g, "E_std", datatype(Float64), (num_iters,))
        create_dataset(g, "MC_acc_rate", datatype(Float64), (num_iters,))
        create_dataset(g, "autocorr_time", datatype(Float64), (num_iters,))
        create_dataset(g, "step_size", datatype(Float64), (num_iters,))
        create_dataset(g, "sample_every", datatype(Float64), (num_iters,))
        create_dataset(g, "iter_time", datatype(Float64), (num_iters,))

        p = create_group(fid, "parameters")
        p["N"] = params.system.N
        p["a_s"] = params.system.a_s
        p["g"] = params.system.g
        p["hbar"] = params.system.ħ
        p["mu"] = params.system.μ
        p["omega"] = params.system.ω
        p["a_0"] = params.system.a_0
        p["omega_x"] = params.system.ωx
        p["omega_y"] = params.system.ωy
        p["omega_z"] = params.system.ωz
        p["ax"] = params.system.ax
        p["ay"] = params.system.ay
        p["az"] = params.system.az
        p["M"] = params.sampler.M
        p["sample_every"] = params.sampler.sample_every
        p["max_sample_every"] = params.sampler.max_sample_every
        p["burn_in"] = params.sampler.burn_in
        p["step_size"] = params.optim.step_size
        p["eta"] = params.optim.η
        p["lambda"] = params.optim.λ
        p["num_iters"] = params.optim.num_iters
        p["iter"] = params.optim.iter
        p["cutoff"] = params.interp.cutoff
        p["interp_max"] = params.interp.interp_max
        p["N_interp"] = params.interp.N_interp
        p["tau_0"] = params.aux.τ_0
        p["θ_diff"] = params.aux.θ_diff
        p["U1_z_s"] = params.aux.U1_z_s
        p["grid_points"] = params.aux.grid_points
        p["MPI_nworkers"] = mpi_cache.nworkers

        s = create_group(fid, "state")
        # 1D runs have ωx = ωy = 0 and one coordinate per particle
        if params.system.ωx == 0 && params.system.ωy == 0 
            create_dataset(s, "X_init", datatype(Float64), (params.system.N,))
        else
            create_dataset(s, "X_init", datatype(Float64), (3, params.system.N,))
        end
    end
end

function prepare_measurement_data(filename::String; bins=100)
    h5open("measurement_$filename.h5", "w") do fid
        h = create_group(fid, "histograms")
        create_dataset(h, "r_n", datatype(Float64), (bins,))
        create_dataset(h, "n", datatype(Float64), (bins,))
        create_dataset(h, "r_P", datatype(Float64), (bins,))
        create_dataset(h, "P", datatype(Float64), (bins,))
        create_dataset(h, "r_R", datatype(Float64), (bins,))
        create_dataset(h, "R", datatype(Float64), (bins,))

        create_dataset(h, "r_n_z", datatype(Float64), (bins,))
        create_dataset(h, "n_z", datatype(Float64), (bins,))
        create_dataset(h, "r_P_z", datatype(Float64), (bins,))
        create_dataset(h, "P_z", datatype(Float64), (bins,))

        m = create_group(fid, "measurements")
        create_dataset(m, "E_avg", datatype(Float64))
        create_dataset(m, "E_std", datatype(Float64))
        create_dataset(m, "SvN", datatype(Float64))
        create_dataset(m, "S2", datatype(Float64))
        create_dataset(m, "K", datatype(Float64))
        create_dataset(m, "depletion", datatype(Float64))
        create_dataset(m, "fidelity", datatype(Float64))

        # Grid-dependent datasets written dynamically at save time
        create_group(fid, "obdm")
        create_group(fid, "wavefunction")
        create_group(fid, "correlations")
    end
end

function read_optimization_data(filename::String)
    params_dict = Dict{String,Any}()
    iterations  = Dict{String,Any}()
    X_init      = nothing

    h5open("optimization_$filename.h5", "r") do fid
        p = fid["parameters"]
        for name in keys(p)
            params_dict[name] = read(p[name])
        end

        g = fid["iterations"]
        for name in keys(g)
            iterations[name] = read(g[name])
        end

        if haskey(fid, "state/X_init")
            X_init = read(fid["state/X_init"])
        end
    end

    system = SystemParams(
        params_dict["N"],
        params_dict["a_s"],
        params_dict["g"],
        params_dict["hbar"],
        params_dict["mu"],
        params_dict["omega"],
        params_dict["a_0"],
        params_dict["omega_x"],
        params_dict["omega_y"],
        params_dict["omega_z"],
        params_dict["ax"],
        params_dict["ay"],
        params_dict["az"],
    )

    sampler = SamplerParams(
        params_dict["M"],
        params_dict["sample_every"],
        params_dict["max_sample_every"],
        params_dict["burn_in"]
    )

    optim = OptimParams(
        params_dict["step_size"],
        params_dict["eta"],
        params_dict["lambda"],
        0.0,                        # ν_guess: not stored, set by the caller
        params_dict["num_iters"],
        params_dict["iter"]
    )

    interp = InterpParams(
        params_dict["cutoff"],
        params_dict["interp_max"],
        params_dict["N_interp"],
        0.0                         # cut_r: recomputed from θ
    )

    aux = AuxParams(
        params_dict["tau_0"],
        params_dict["θ_diff"],
        params_dict["U1_z_s"],
        params_dict["grid_points"]
    )

    params = Parameters(system, sampler, optim, interp, aux)
    return (params = params, iterations = iterations, X_init = X_init)
end

function read_measurement_data(filename::String)
    histograms   = Dict{String,Any}()
    measurements = Dict{String,Any}()

    h5open("measurement_$filename.h5", "r") do fid
        h = fid["histograms"]
        for name in keys(h)
            histograms[name] = read(h[name])
        end

        m = fid["measurements"]
        for name in keys(m)
            measurements[name] = read(m[name])
        end
    end

    return (histograms = histograms, measurements = measurements)
end

"""
    setup_run(filename, params, θ_init, mpi_cache) -> (params, θ, iter, X_last)

Create the run directory `filename` and `cd` into it. If the directory already exists, restart from
the last completed iteration in its `optimization_<filename>.h5`: the parameters, θ and walker
positions are then read from that file, except `ν_guess`, which is kept from `params`. On a fresh
start, `params` and `θ_init` are returned unchanged and the HDF5 file is created. Call on every rank.
"""
function setup_run(filename::String, params::Parameters, θ_init::Vector{Float64}, mpi_cache::MPI_cache)
    θ      = copy(θ_init)
    iter   = 1
    X_last = nothing

    # Only rank 0 makes the filesystem decision
    restart = MPI.Bcast(mpi_cache.rank == 0 && isdir(filename), 0, mpi_cache.comm)
    if mpi_cache.rank == 0 && !restart
        mkdir(filename)
    end
    MPI.Barrier(mpi_cache.comm)
    cd(filename)

    if restart
        ν_guess = params.optim.ν_guess      # not stored in the HDF5 file
        data    = read_optimization_data(filename)
        params  = data.params
        params.optim.ν_guess = ν_guess
        iter    = params.optim.iter
        if iter > 1
            θ      = vec(data.iterations["theta"][iter-1, :])
            X_last = data.X_init
            length(θ) == length(θ_init) || error("Restart file does not contain $(length(θ_init)) parameters.")
            mpi_cache.rank == 0 && println("Restarting from iteration ", iter-1, ", θ = ", θ)
        else
            mpi_cache.rank == 0 && println("No completed iterations found, starting fresh.")
        end
    elseif mpi_cache.rank == 0
        prepare_optimization_data(filename, params.optim.num_iters, params, mpi_cache; nparams=length(θ_init))
    end
    MPI.Barrier(mpi_cache.comm)

    return params, θ, iter, X_last
end

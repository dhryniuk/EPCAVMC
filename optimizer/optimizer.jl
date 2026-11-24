export Opt1D, Opt3D_Iso, Opt3D_3Aniso, Opt3D_4Aniso, optimize!, sample_ground_state!

"""
State of a variational ansatz: parameters `θ`, run parameters, MPI information, the contact parameter
`ν`, the interpolant `U_itp` for the current `ν`, and the last walker positions `X_last` (`nothing`
before the first burn-in).
"""
abstract type Optimizer end

abstract type Opt3D <: Optimizer end

abstract type Opt3D_Aniso <: Opt3D end

"""
1D ansatz with `θ = [α, β]`: each pair contributes `U(-ν, 1/2, α²r²/a_0²) exp(-βr²/(2a_0²))`, with `ν`
from the contact condition for the coupling `g`.
"""
mutable struct Opt1D{T} <: Optimizer 
    θ::Vector{Float64}
    params::Parameters
    mpi_cache::MPI_cache
    ν::Float64
    U_itp::UInterp{T}
    X_last::Union{Vector{Float64}, Nothing}
end

"""
Isotropic 3D ansatz with `θ = [α, β]`: each pair contributes `U(-ν, 3/2, α²r²/a_0²) exp(-βr²/(2a_0²))`,
with `ν` such that this vanishes at the hard-sphere contact `r = a_s`.
"""
mutable struct Opt3D_Iso{T} <: Opt3D 
    θ::Vector{Float64}
    params::Parameters
    mpi_cache::MPI_cache
    ν::Float64
    U_itp::UInterp{T}
    X_last::Union{Matrix{Float64}, Nothing}
end

"""
Three-parameter axially symmetric ansatz with
`θ = [α, β⊥, β_z]`.

This variant requires `ω_x = ω_y` and `a_x = a_y`.  Its Tricomi
factor is radial in physical coordinates, and the two transverse Gaussian
parameters are tied exactly as `β_x = β_y = β⊥`.
"""
mutable struct Opt3D_3Aniso{T} <: Opt3D_Aniso
    θ::Vector{Float64}
    params::Parameters
    mpi_cache::MPI_cache
    ν::Float64
    U_itp::UInterp{T}
    X_last::Union{Matrix{Float64}, Nothing}

    function Opt3D_3Aniso(θ::Vector{Float64}, params::Parameters,
                           mpi_cache::MPI_cache, ν::Float64,
                           U_itp::UInterp{T},
                           X_last::Union{Matrix{Float64}, Nothing}) where {T}
        length(θ) == 3 || throw(ArgumentError(
            "Opt3D_3Aniso requires θ = [α, β⊥, β_z]",
        ))
        θ[1] > 0.0 || throw(DomainError(θ[1], "α must be positive"))
        system = params.system
        is_axial = isapprox(system.ωx, system.ωy; rtol=1e-10) &&
                   isapprox(system.ax, system.ay; rtol=1e-10)
        is_axial || throw(ArgumentError(
            "Opt3D_3Aniso requires axial symmetry: ω_x = ω_y and a_x = a_y",
        ))
        return new{T}(θ, params, mpi_cache, ν, U_itp, X_last)
    end
end

"""
Four-parameter anisotropic ansatz with
`θ = [α, β_x, β_y, β_z]`.

The single `α` is referenced to `params.system.a_0`, so the Tricomi argument is
isotropic in physical coordinates and its zero surface is the sphere `|r| = a_s`.
"""
mutable struct Opt3D_4Aniso{T} <: Opt3D_Aniso
    θ::Vector{Float64}
    params::Parameters
    mpi_cache::MPI_cache
    ν::Float64
    U_itp::UInterp{T}
    X_last::Union{Matrix{Float64}, Nothing}
end

"""
Run SR iterations `iter_init:num_iters`, writing θ, the energy and the sampler settings of each to
`optimization_<filename>.h5`. Return the histories of θ, energy and error on rank 0.
"""
function optimize!(opt::Optimizer, filename::String, iter_init::Int64)
    θ = opt.θ; ν = opt.ν; U_itp = opt.U_itp; params = opt.params; mpi_cache = opt.mpi_cache

    comm = mpi_cache.comm
    rank = mpi_cache.rank
    N = params.system.N
    num_iters = params.optim.num_iters

    if rank == 0
        θ_hist  = Vector{Vector{Float64}}()
        Emean_hist = Float64[]
        Estd_hist  = Float64[]
    end

    # Burn in only for a fresh run; restarts continue from the saved walkers
    ν_contact_condition!(opt)
    if opt.X_last == nothing
        X_init = burn_in_X!(opt)
    else
        X_init = opt.X_last
    end

    for iter in iter_init:1:num_iters
        params.optim.iter = params.optim.iter + 1

        ν_contact_condition!(opt)
        t_0 = time()
        θ_new, E_avg, E_std_naive, acc_rate, E_list, X_init = SR!(X_init, opt; λ_rel=params.optim.λ)
        local_iter_time = time() - t_0
        iter_time = MPI.Reduce(local_iter_time, MPI.SUM, comm; root=0)
        opt.X_last = X_init

        buf = [acc_rate]
        recv = rank == 0 ? zeros(Float64, 1) : nothing
        MPI.Reduce!(buf, recv, MPI.SUM, 0, comm)

        if rank == 0
            println("ITERATION $iter:")
            println("ν = ", opt.ν)
            acc_mean = recv[1] / mpi_cache.nworkers
            println("   mean Metropolis acceptance rate = ", round(acc_mean, digits=1), "%")
            println("   interp_max → ", params.interp.interp_max)

            params.optim.step_size = _adjust_step_size(params.optim.step_size, acc_mean)
            println("   sample_every → ", params.sampler.sample_every)
            println("   step_size → ", params.optim.step_size)

            E_std_corrected, params.sampler.sample_every, autocorr_time = _rescale_MC_error(E_std_naive, E_list, params)
            println("   autocorrelation time = ", autocorr_time)

            opt.θ .= θ_new
            println("   θ → ", θ)
            push!(θ_hist, copy(θ))
            push!(Emean_hist, E_avg)
            push!(Estd_hist, E_std_corrected)

            Em = E_avg / N
            Es = E_std_corrected / N
            println("   ⟨E⟩ = $Em ± $Es")

            h5open("optimization_$filename.h5", "r+") do fid
                fid["iterations/theta"][iter, :] = θ
                fid["iterations/E_avg"][iter] = E_avg
                fid["iterations/E_std"][iter] = E_std_corrected
                fid["iterations/MC_acc_rate"][iter] = acc_mean
                fid["iterations/autocorr_time"][iter] = autocorr_time
                fid["iterations/step_size"][iter] = params.optim.step_size
                fid["iterations/sample_every"][iter] = params.sampler.sample_every
                fid["iterations/iter_time"][iter] = iter_time/mpi_cache.nworkers
            
                write(fid["parameters/step_size"], params.optim.step_size)
                write(fid["parameters/sample_every"], params.sampler.sample_every)
                write(fid["parameters/θ_diff"], params.aux.θ_diff)

                # Walker positions for restarts
                if opt isa Opt1D
                    fid["state/X_init"][:] = X_init
                else
                    fid["state/X_init"][:, :] = X_init
                end

                write(fid["parameters/iter"], params.optim.iter)
            end
        end
        # θ and the adapted sampler settings were updated on rank 0 only
        MPI.Bcast!(θ, 0, comm)

        buf_sample = [rank == 0 ? params.sampler.sample_every : 0]
        MPI.Bcast!(buf_sample, 0, comm)
        params.sampler.sample_every = buf_sample[1]

        buf_step = [rank == 0 ? params.optim.step_size : 0.0]
        MPI.Bcast!(buf_step, 0, comm)
        params.optim.step_size = buf_step[1]
    end

    if rank == 0
        return θ_hist, Emean_hist, Estd_hist, X_init
    else
        return [θ], NaN, NaN, X_init
    end
end

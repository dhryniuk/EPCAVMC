module EPCAVMC

using LinearAlgebra, Statistics, SpecialFunctions, HypergeometricFunctions, Roots, Interpolations, MPI, HDF5

# Utilities
include("utils/mpi.jl")
include("utils/parameters.jl")
include("utils/utils.jl")
include("utils/data_management.jl")

# Optimizer
include("optimizer/optimizer.jl")
include("optimizer/SR_1D.jl")
include("optimizer/SR_3D.jl")
include("optimizer/SR_3D_4aniso.jl")
include("optimizer/SR_3D_3aniso.jl")

# Ansatz
include("ansatz/ansatz_1D.jl")
include("ansatz/ansatz_3D_iso.jl")
include("ansatz/ansatz_3D_4aniso.jl")
include("ansatz/ansatz_3D_3aniso.jl")

# Local energy
include("energy/energy_1D.jl")
include("energy/energy_3D_iso.jl")
include("energy/energy_3D_4aniso.jl")
include("energy/energy_3D_3aniso.jl")

# Metropolis samplers
include("samplers/metropolis_1D.jl")
include("samplers/metropolis_3D.jl")
include("samplers/metropolis_3D_iso.jl")
include("samplers/metropolis_3D_4aniso.jl")
include("samplers/metropolis_3D_3aniso.jl")
include("samplers/autocorrelation.jl")

# Observables
include("observables/OBDM_1D.jl")
include("observables/OBDM_3D_iso.jl")
include("observables/observables.jl")

end

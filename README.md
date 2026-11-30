# EPCAVMC

**E**xact **P**air-**C**orrelated **A**nsatz **V**ariational **M**onte **C**arlo for the ground state of N bosons in a harmonic trap, written in Julia. Each pair of particles is
correlated through the exact two-body solution in the trap, with variational parameters.
It covers two kinds of interaction:

- **1D**: contact interaction g δ(x).
- **3D**: hard spheres of diameter a_s (the s-wave scattering length), in isotropic, axially symmetric
  and fully anisotropic traps.

The trial wavefunctions are optimised by stochastic reconfiguration, with sampling parallelised over
MPI ranks. For the optimised state, the code measures the energy with an autocorrelation-corrected
error, and the one-body density matrix (OBDM). From the OBDM it computes the condensate fraction and
depletion and the one-particle entanglement entropies. It also produces density, pair-distance and
three-body hyperradius histograms.

## Trial wavefunctions

Every trial state puts the centre of mass R in its exact harmonic-oscillator ground state and
correlates each pair through a Tricomi confluent hypergeometric function U(a, b, z) times a Gaussian.

**1D**, with variational parameters θ = [α, β]:

```math
\Psi = e^{-N m\omega R^2/2\hbar} \prod_{i \lt j} U\left(-\nu, \tfrac{1}{2}, \frac{\alpha^2 x_{ij}^2}{a_0^2}\right) e^{-\beta x_{ij}^2/2a_0^2},
```

where ν follows from the contact condition α Γ(1/2 − ν)/Γ(−ν) = −g/(2ħω a_0).

**3D, isotropic**, θ = [α, β]: the same form with U(−ν, 3/2, α² r_ij²/a_0²), where ν places the
node of U at the hard-sphere contact r_ij = a_s.

**3D, anisotropic**: the same Tricomi factor, with one Gaussian width per axis,
exp(−Σ_n β_n r_ij,n² / 2a_n²), where a_n = √(ħ/μω_n).

- `3aniso` (θ = [α, β⊥, β_z]) is for axial traps, ω_x = ω_y.
- `4aniso` (θ = [α, β_x, β_y, β_z]) is for general traps.

Here a_0 = √(ħ/μω) is the oscillator length of the relative motion, with μ = m/2 the reduced mass.

## Installation

The code was tested with Julia 1.13. Install the dependencies once:

```sh
julia -e 'using Pkg; Pkg.add(["SpecialFunctions", "HypergeometricFunctions", "Roots", "Interpolations", "MPI", "HDF5", "Plots"])'
```

To run on several MPI ranks, MPI.jl provides its own launcher, `mpiexecjl`:

```sh
julia -e 'using MPI; MPI.install_mpiexecjl()'
```

## Running the examples

Each script in `example_scripts/` optimises a trial state and then measures it:

```sh
mpiexecjl -n 4 julia example_scripts/1D_gas.jl       [params.toml] [N] [g]
mpiexecjl -n 4 julia example_scripts/3D_gas_iso.jl   [params.toml] [N] [a_s]
mpiexecjl -n 4 julia example_scripts/3D_gas_aniso.jl [params.toml] [N] [a_s]
```

You can also run them as plain `julia example_scripts/<script>.jl`, on a single process.

- **Parameters:** by default each script reads the `params_*.toml` file next to it. N and g (or
  a_s) on the command line override that file. In the anisotropic file, the top-level `ansatz` key
  selects `3aniso` or `4aniso`.
- **Output:** results go to a directory in the current working directory, named after the system,
  e.g. `vmc_3D_N100_as0.00433/`.
- **Restarts:** if that directory already exists, the optimisation restarts from the last completed
  iteration.

The parameter files use ħ = ω = 1 and μ = 1/2 (m = 1). Lengths are then in units of the oscillator
length a_ho = √(ħ/mω), and energies in ħω. The printed energy is per particle.

## Output

Each run directory contains:

- `optimization_<name>.h5`: θ, the energy and its error at every iteration, plus the walker
  positions for restarts.
- `measurement_<name>.h5`: the final energy and the histograms. For 1D and isotropic 3D it also
  holds the OBDM, its spectrum, the depletion, the von Neumann and Rényi-2 entropies (`SvN`, `S2`),
  K = 1/Σp², and the overlap of the condensate orbital with the non-interacting ground state.
- PNG figures of the same quantities.

## Repository layout

| Directory | Contents |
|---|---|
| `ansatz/` | trial wavefunctions, their parameter derivatives and contact conditions |
| `energy/` | local energies |
| `samplers/` | Metropolis sampling and autocorrelation analysis |
| `optimizer/` | stochastic reconfiguration and the optimisation loop |
| `observables/` | OBDM estimators, spectra, entropies and histograms |
| `utils/` | parameters, MPI helpers, Tricomi-function interpolation and HDF5 I/O |
| `example_scripts/` | complete 1D, isotropic 3D and anisotropic 3D runs with parameter files |

## Licence

MIT; see [LICENSE](LICENSE).

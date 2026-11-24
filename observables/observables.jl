export full_ρ, entropies_from_eigs, condensate_hist, pairdistance_hist, hyperradius_hist, g2_hist_abs_Rr_limited, condensate_hist_anisotropic, pairdistance_hist_anisotropic

"""
Return the purity `T = Σp²`, `S2 = -log T`, the von Neumann entropy `SvN`, `K = 1/T` and the depletion
from OBDM eigenvalues in any order, with occupations `p` normalised to one. Negative eigenvalues are
clipped to zero.
"""
function entropies_from_eigs(evals)
    λ = real.(evals)
    λ = clamp.(λ, 0.0, Inf)
    s = sum(λ)
    if s == 0.0
        # Degenerate case: uniform distribution
        ng = length(λ)
        λ .= 1.0/ng
    else
        λ ./= s
    end

    T          = sum(λ.^2)
    S2         = -log(T)
    # 0 log 0 = 0
    SvN        = -sum(ifelse.(λ .> 0.0, λ .* log.(λ), 0.0))
    K          = 1.0 / T
    depletion  = 1.0 - maximum(λ)     # fraction outside the dominant mode

    return (S2=S2, T=T, SvN=SvN, K=K, λ=λ, depletion=depletion)
end


### --- Values histogrammed from the samples --- ###
# Samples are X[N_samples, atom_position] in 1D and X[N_samples, dimension, atom_position] in 3D

"""
Return the distance of every atom from the trap centre, and the number of spatial dimensions.
"""
function _compute_radial_distances(X::Array{Float64})
    if ndims(X) == 2
        vals = abs.(vec(X))
        dim = 1
    elseif ndims(X) == 3
        vals = [sqrt(sum(X[i, :, j].^2)) for i in 1:size(X, 1), j in 1:size(X, 3)]
        vals = vec(vals)
        dim = size(X, 2)
    else
        error("X must be 2D or 3D array")
    end
    return vals, dim
end

"""
Return the distance of every pair of atoms.
"""
function _compute_pairwise_distances(X::Array{Float64})
    if ndims(X) == 2
        n_samples, n_particles = size(X)
        dists = Float64[]
        sizehint!(dists, n_samples * n_particles * (n_particles - 1) ÷ 2)

        for i in 1:n_samples
            xi = @view X[i, :]
            for a in 1:n_particles-1
                for b in a+1:n_particles
                    push!(dists, abs(xi[a] - xi[b]))
                end
            end
        end

    elseif ndims(X) == 3
        n_samples, n_dims, n_particles = size(X)
        dists = Float64[]
        sizehint!(dists, n_samples * n_particles * (n_particles - 1) ÷ 2)

        for i in 1:n_samples
            for a in 1:n_particles-1
                for b in a+1:n_particles
                    dist_sq = 0.0
                    for d in 1:n_dims
                        diff = X[i, d, a] - X[i, d, b]
                        dist_sq += diff * diff
                    end
                    push!(dists, sqrt(dist_sq))
                end
            end
        end

    else
        error("X must be 2D or 3D array")
    end

    return dists
end

"""
Return the hyperradius √((r_ab² + r_bc² + r_ca²)/3) of every triplet of atoms.
"""
function _compute_hyperradii(X::Array{Float64})
    if ndims(X) == 2
        n_samples, n_particles = size(X)
        rads = Float64[]
        sizehint!(rads, n_samples * n_particles * (n_particles - 1) * (n_particles - 2) ÷ 6)

        for i in 1:n_samples
            xi = @view X[i, :]
            for a in 1:n_particles-2
                for b in a+1:n_particles-1
                    for c in b+1:n_particles
                        r2 = (xi[a] - xi[b])^2 + (xi[b] - xi[c])^2 + (xi[c] - xi[a])^2
                        push!(rads, sqrt(r2 / 3))
                    end
                end
            end
        end

    elseif ndims(X) == 3
        n_samples, n_dims, n_particles = size(X)
        rads = Float64[]
        sizehint!(rads, n_samples * n_particles * (n_particles - 1) * (n_particles - 2) ÷ 6)

        for i in 1:n_samples
            for a in 1:n_particles-2
                for b in a+1:n_particles-1
                    for c in b+1:n_particles
                        dist_ab_sq = 0.0
                        for d in 1:n_dims
                            diff = X[i, d, a] - X[i, d, b]
                            dist_ab_sq += diff * diff
                        end

                        dist_bc_sq = 0.0
                        for d in 1:n_dims
                            diff = X[i, d, b] - X[i, d, c]
                            dist_bc_sq += diff * diff
                        end

                        dist_ca_sq = 0.0
                        for d in 1:n_dims
                            diff = X[i, d, c] - X[i, d, a]
                            dist_ca_sq += diff * diff
                        end

                        r2 = dist_ab_sq + dist_bc_sq + dist_ca_sq
                        push!(rads, sqrt(r2 / 3))
                    end
                end
            end
        end

    else
        error("X must be 2D or 3D array")
    end

    return rads
end

"""
Return the distance of every atom from the trap axis, ρ = √(x² + y²), and from the z = 0 plane, |z|.
"""
function _compute_anisotropic_coordinates(X::Array{Float64, 3})
    M, _, N = size(X)
    r_xy = [sqrt(X[i, 1, j]^2 + X[i, 2, j]^2) for i in 1:M, j in 1:N] |> vec
    z    = abs.(vec(X[:, 3, :]))   # folded: sign of z does not matter
    return r_xy, z
end

"""
Return the transverse (ρ) and axial (|z|) separation of every pair of atoms.
"""
function _compute_anisotropic_pairwise_distances(X::Array{Float64, 3})
    M, _, N = size(X)
    ρ_dists = Float64[]
    z_dists   = Float64[]

    pairs_per_sample = N * (N - 1) ÷ 2
    sizehint!(ρ_dists, M * pairs_per_sample)
    sizehint!(z_dists, M * pairs_per_sample)

    for i in 1:M
        for a in 1:N-1
            for b in a+1:N
                dx = X[i, 1, a] - X[i, 1, b]
                dy = X[i, 2, a] - X[i, 2, b]
                push!(ρ_dists, sqrt(dx*dx + dy*dy))

                dz = X[i, 3, a] - X[i, 3, b]
                push!(z_dists, abs(dz))
            end
        end
    end
    return ρ_dists, z_dists
end


### --- Histogram construction --- ###

"""
Count `vals` in `nbins` bins of the given width starting at `lo`; `hi` itself goes into the last bin.
Values outside [lo, hi] are piled into the end bins, or skipped with `drop_outside`.
"""
function _bin_counts(vals, lo, hi, width, nbins; drop_outside::Bool=false)
    counts = zeros(Int, nbins)
    for v in vals
        drop_outside && !(lo <= v <= hi) && continue
        idx = v == hi ? nbins : clamp(floor(Int, (v - lo) / width) + 1, 1, nbins)
        counts[idx] += 1
    end
    return counts
end

_bin_centers(edges, nbins) = [(edges[k] + edges[k+1]) / 2 for k in 1:nbins]

"""
Histogram `vals` in `nbins` bins spanning `xrange`, or the range of the data if nothing. With `normalize`,
the counts become a probability density per unit length (dim = 1) or per unit volume of the spherical
shell |r| ∈ bin (dim = 3). If the range has zero width, every bin gets the same value
(zero_width = :fill), or the range is widened by 1e-12 relative (zero_width = :widen).
"""
function _histogram(vals, nbins, xrange, normalize; dim=1, zero_width=:fill)
    isempty(vals) && return Float64[], Float64[]

    minv, maxv = isnothing(xrange) ? (minimum(vals), maximum(vals)) : xrange
    if zero_width === :widen && maxv == minv
        maxv += max(abs(minv), 1.0) * 1e-12
    end
    edges = range(minv, stop=maxv, length=nbins+1)
    width = (maxv - minv) / nbins

    if zero_width === :fill && width == 0
        centers = collect(edges[1:end-1]) .+ 0.5 * width
        return normalize ? (centers, fill(1.0/nbins, nbins)) : (centers, fill(length(vals), nbins))
    end

    counts  = _bin_counts(vals, minv, maxv, width, nbins)
    centers = _bin_centers(edges, nbins)
    normalize || return centers, counts

    if dim == 1
        return centers, counts ./ (sum(counts) * width)
    elseif dim == 3
        density = zeros(Float64, nbins)
        for i in 1:nbins
            shell_volume = (4π/3) * (edges[i+1]^3 - edges[i]^3)
            density[i] = counts[i] / (sum(counts) * shell_volume)
        end
        return centers, density
    else
        error("Unsupported dimension: $dim")
    end
end

"""
Return the centres, counts, edges and width of a histogram of `vals`. Unlike `_histogram`, nothing is
counted unless the range has positive width.
"""
function _histogram_with_edges(vals, nbins, xrange; drop_outside::Bool)
    isempty(vals) && return Float64[], Int[], Float64[], 0.0

    lo, hi = isnothing(xrange) ? (minimum(vals), maximum(vals)) : xrange
    width  = (hi - lo) / nbins
    edges  = range(lo, stop=hi, length=nbins + 1)
    counts = width > 0 ? _bin_counts(vals, lo, hi, width, nbins; drop_outside=drop_outside) : zeros(Int, nbins)
    return _bin_centers(edges, nbins), counts, collect(edges), width
end

"""
Histogram transverse (ρ) and axial (|z|) values; with `normalize`, as densities per unit ring area
π(ρ_outer² - ρ_inner²) and per unit length respectively.
"""
function _anisotropic_histograms(ρ_vals, z_vals, nbins, xy_range, z_range, normalize; drop_outside::Bool)
    xy_centers, xy_counts, xy_edges, _       = _histogram_with_edges(ρ_vals, nbins, xy_range; drop_outside=drop_outside)
    z_centers,  z_counts,  _,        z_width = _histogram_with_edges(z_vals,   nbins, z_range;  drop_outside=drop_outside)

    normalize || return (xy_centers, xy_counts), (z_centers, z_counts)

    total_xy = sum(xy_counts)
    total_z  = sum(z_counts)
    xy_density = [xy_counts[k] / (total_xy * π * (xy_edges[k+1]^2 - xy_edges[k]^2)) for k in 1:nbins]
    z_density  = z_counts ./ (total_z * z_width)

    return (xy_centers, xy_density), (z_centers, z_density)
end


### --- Histograms --- ###
# The methods taking `comm` gather the values of all ranks; only the root returns the histogram, the other
# ranks return empty arrays.

"""
Histogram the single-particle density: of |x| (1D) or of |r|, normalised per spherical shell volume (3D).
"""
function condensate_hist(X::Array{Float64}; nbins::Int=100, xrange=nothing, normalize::Bool=false)
    vals, dim = _compute_radial_distances(X)
    return _histogram(vals, nbins, xrange, normalize; dim=dim)
end

function condensate_hist(X::Array{Float64}, comm; nbins::Int=100, xrange=nothing, normalize::Bool=false)
    vals, dim = _compute_radial_distances(X)
    all_vals = MPI.Gather(vals, comm; root=0)
    MPI.Comm_rank(comm) == 0 || return Float64[], Float64[]
    return _histogram(all_vals, nbins, xrange, normalize; dim=dim)
end

function pairdistance_hist(X::Array{Float64}; nbins::Int=100, rrange=nothing, normalize::Bool=false)
    return _histogram(_compute_pairwise_distances(X), nbins, rrange, normalize)
end

function pairdistance_hist(X::Array{Float64}, comm; nbins::Int=100, rrange=nothing, normalize::Bool=false)
    dists = MPI.Gather(_compute_pairwise_distances(X), comm; root=0)
    MPI.Comm_rank(comm) == 0 || return Float64[], Float64[]
    return _histogram(dists, nbins, rrange, normalize)
end

function hyperradius_hist(X::Array{Float64}; nbins::Int=100, rrange=nothing, normalize::Bool=false)
    return _histogram(_compute_hyperradii(X), nbins, rrange, normalize; zero_width=:widen)
end

function hyperradius_hist(X::Array{Float64}, comm; nbins::Int=100, rrange=nothing, normalize::Bool=false)
    rads = MPI.Gather(_compute_hyperradii(X), comm; root=0)
    MPI.Comm_rank(comm) == 0 || return Float64[], Float64[]
    return _histogram(rads, nbins, rrange, normalize; zero_width=:widen)
end

"""
Histogram the single-particle density in the transverse plane (ρ) and along the axis (|z|). Values
outside an explicit range go into the end bins here, but are skipped by the method taking `comm`.
"""
function condensate_hist_anisotropic(X::Array{Float64, 3}; nbins::Int = 100, xy_range = nothing, z_range = nothing, normalize::Bool = false)
    r_xy, z = _compute_anisotropic_coordinates(X)
    return _anisotropic_histograms(r_xy, z, nbins, xy_range, z_range, normalize; drop_outside=false)
end

function condensate_hist_anisotropic(X::Array{Float64, 3}, comm; nbins::Int = 100, xy_range = nothing, z_range = nothing, normalize::Bool = false)
    r_xy, z = _compute_anisotropic_coordinates(X)
    all_rxy = MPI.Gather(r_xy, comm; root=0)
    all_z   = MPI.Gather(z, comm; root=0)
    MPI.Comm_rank(comm) == 0 || return (Float64[], Float64[]), (Float64[], Float64[])
    return _anisotropic_histograms(all_rxy, all_z, nbins, xy_range, z_range, normalize; drop_outside=true)
end

"""
Histogram the transverse (ρ) and axial (|z|) pair separations; values outside an explicit range are skipped.
"""
function pairdistance_hist_anisotropic(X::Array{Float64, 3}; nbins::Int = 100, xy_range = nothing, z_range = nothing, normalize::Bool = false)
    ρ_vals, z_vals = _compute_anisotropic_pairwise_distances(X)
    return _anisotropic_histograms(ρ_vals, z_vals, nbins, xy_range, z_range, normalize; drop_outside=true)
end

function pairdistance_hist_anisotropic(X::Array{Float64, 3}, comm; nbins::Int = 100, xy_range = nothing, z_range = nothing, normalize::Bool = false)
    ρ_vals, z_vals = _compute_anisotropic_pairwise_distances(X)
    all_ρ = MPI.Gather(ρ_vals, comm; root=0)
    all_z   = MPI.Gather(z_vals, comm; root=0)
    MPI.Comm_rank(comm) == 0 || return (Float64[], Float64[]), (Float64[], Float64[])
    return _anisotropic_histograms(all_ρ, all_z, nbins, xy_range, z_range, normalize; drop_outside=true)
end

"""
Return the pair correlation g₂ of 1D samples on bins of `R = |x_a + x_b|/2 < R_max` and
`r = |x_a - x_b| < r_max`: the pair density over `ρ(x_a)ρ(x_b)`, so uncorrelated particles give (N-1)/N.
"""
function g2_hist_abs_Rr_limited(X::Array{Float64}; nbins_R::Int=100, nbins_r::Int=100, nbins_x::Int=100, R_max::Float64=5.0, r_max::Float64=2.0, xrange=nothing)
    n_snapshots, N = size(X)
    isempty(X) && return Float64[], Float64[], Array{Float64}(undef,0,0)

    # Single-particle density of |x|, on bins covering all particles
    max_x_abs = isnothing(xrange) ? maximum(abs.(X)) : maximum(abs.(xrange))
    dx = (2 * max_x_abs) / nbins_x

    dR = R_max / nbins_R
    dr = r_max / nbins_r

    R_centers = collect(range(0.5*dR, stop=R_max-0.5*dR, length=nbins_R))
    r_centers = collect(range(0.5*dr, stop=r_max-0.5*dr, length=nbins_r))

    h1_abs = zeros(Float64, nbins_x)
    h2_abs = zeros(Float64, nbins_R, nbins_r)

    bin_idx_x(x) = clamp(Int(floor(abs(x)/dx)) + 1, 1, nbins_x)
    bin_idx_R(R) = Int(floor(R/dR)) + 1
    bin_idx_r(r) = Int(floor(r/dr)) + 1

    for s in 1:n_snapshots
        xs = @view X[s, :]
        for a in 1:N
            h1_abs[bin_idx_x(xs[a])] += 1
            for b in 1:N
                if a == b; continue; end

                R_val = abs((xs[a] + xs[b]) / 2.0)
                r_val = abs(xs[a] - xs[b])

                if R_val < R_max && r_val < r_max
                    h2_abs[bin_idx_R(R_val), bin_idx_r(r_val)] += 1
                end
            end
        end
    end

    # h1 folds ±x together, hence the factor 1/2
    h1_avg = (h1_abs ./ n_snapshots) ./ 2.0
    h2_avg = h2_abs ./ n_snapshots

    g2 = zeros(Float64, nbins_R, nbins_r)
    denom = zeros(Float64, nbins_R, nbins_r)

    for i in 1:nbins_R
        for j in 1:nbins_r
            pos1 = abs(R_centers[i] + 0.5 * r_centers[j])
            pos2 = abs(R_centers[i] - 0.5 * r_centers[j])

            # Only where both positions lie inside the density histogram
            if pos1 < max_x_abs && pos2 < max_x_abs
                ρ1 = h1_avg[bin_idx_x(pos1)] / dx
                ρ2 = h1_avg[bin_idx_x(pos2)] / dx
                # Factor of 4: the four quadrants (±R, ±r) fold onto the same (|R|, |r|) bin
                denom[i, j] = 4.0 * (ρ1 * ρ2 * dR * dr)
            end
        end
    end

    # Bins without a denominator keep g₂ = 0
    mask = denom .> 1e-15
    g2[mask] .= h2_avg[mask] ./ denom[mask]

    return R_centers, r_centers, g2
end

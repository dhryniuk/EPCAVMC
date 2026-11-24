function local_energy(X::Matrix{Float64}, opt::Opt3D_3Aniso)
    α, βperp, βz = _unpack_3aniso(opt.θ)
    return _local_energy_radial_aniso(
        X, α, βperp, βperp, βz, opt,
    )
end

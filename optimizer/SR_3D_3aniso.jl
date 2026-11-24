function SR!(X_init::Array{Float64}, opt::Opt3D_3Aniso;
             λ_rel::Float64=1e-3)
    α, _, _ = _unpack_3aniso(opt.θ)
    return _SR_radial_aniso!(X_init, opt, α; λ_rel=λ_rel)
end

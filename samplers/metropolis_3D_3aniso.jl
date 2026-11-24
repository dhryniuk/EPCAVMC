function metropolis_step_single!(X::Matrix{Float64}, X_prop::Matrix{Float64},
                                 log_ψ::Float64, opt::Opt3D_3Aniso)
    α, βperp, βz = _unpack_3aniso(opt.θ)
    return _metropolis_step_single_radial_aniso!(
        X, X_prop, log_ψ, α, βperp, βperp, βz, opt,
    )
end

function burn_in_X!(opt::Opt3D_3Aniso)
    α, _, _ = _unpack_3aniso(opt.θ)
    return _burn_in_X_radial_aniso!(opt, α)
end

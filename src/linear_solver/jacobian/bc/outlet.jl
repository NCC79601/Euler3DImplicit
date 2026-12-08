@inline function _outlet_flux_from_U(
        U_i::SVector{5, T},
        n::SVector{3, T},
        S::SVector{3, T},
        p_mean::T,
        p_target_base::T,
        T_back::T,
        is_avg::Bool,
        profile_blend::T,
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    p_t = _outlet_target_pressure(W_i[5], p_mean, p_target_base, is_avg, profile_blend)
    W_b = _outlet_boundary_state(W_i, n, p_t, p_target_base, T_back, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::OutletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        comm::MPI.Comm
) where {T}
    p_target_base = T(bc.static_pressure)
    T_back = T(bc.backflow_temperature)
    is_avg = bc.pressure_mode == "average"
    blend = T(bc.profile_blend)
    p_mean = is_avg ? _outlet_mean_pressure_from_U(U, pdata, gas, comm) : zero(T)
    _assemble_nodal_bc_jac!(
        M,
        U,
        pdata,
        _outlet_flux_from_U,
        (p_mean, p_target_base, T_back, is_avg, blend, flux, gas)
    )
    return nothing
end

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

function _outlet_mean_pressure_from_U(
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        gas::GasProperties,
        comm::MPI.Comm
)::T where {T}
    p_area_loc = zero(T)
    area_loc = zero(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        area = hypot(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        p_i = pressure(_load_U(U, i), gas)
        p_area_loc += p_i * area
        area_loc += area
    end
    if comm != MPI.COMM_NULL
        p_area_glob = MPI.Allreduce(p_area_loc, +, comm)
        area_glob = MPI.Allreduce(area_loc, +, comm)
        return area_glob > zero(T) ? p_area_glob / area_glob : zero(T)
    end
    return area_loc > zero(T) ? p_area_loc / area_loc : zero(T)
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

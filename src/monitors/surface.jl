@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        n::SVector{3, T},
        bc::InletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::T
)::T where {T}
    Wb = _inlet_boundary_state(Wi, n, bc, gas)
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        ::SVector{3, T},
        bc::SupersonicInletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::T
)::T where {T}
    Wb = _freestream_primitive_state(
        bc.mach, bc.pressure, bc.temperature, bc.direction, gas, T
    )
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        n::SVector{3, T},
        bc::OutletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        p_mean::T
)::T where {T}
    p_base = T(bc.static_pressure)
    p_t = _outlet_target_pressure(
        Wi[5], p_mean, p_base, bc.pressure_mode == "average", T(bc.profile_blend)
    )
    Wb = _outlet_boundary_state(Wi, n, p_t, p_base, T(bc.backflow_temperature), gas)
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        n::SVector{3, T},
        bc::FarfieldBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::T
)::T where {T}
    W_inf = _freestream_primitive_state(
        bc.mach, bc.pressure, bc.temperature, bc.direction, gas, T
    )
    Wb = _farfield_boundary_state(Wi, W_inf, n, gas)
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

@inline function _bc_discrete_mass_flux(
        ::SVector{5, T},
        ::SVector{3, T},
        ::SVector{3, T},
        ::SlipWallBC,
        ::AbstractFlux,
        ::GasProperties,
        ::T
)::T where {T}
    return zero(T)
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        ::SVector{3, T},
        ::Nothing,
        ::AbstractFlux,
        ::GasProperties,
        ::T
)::T where {T}
    return Wi[1] * (Wi[2] * S_nd[1] + Wi[3] * S_nd[2] + Wi[4] * S_nd[3])
end

function _evaluate_surface_field_stats(
        mtype::String,
        field,
        pdata::BoundaryPatchData{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ks_rho::T,
        comm::MPI.Comm
)::T where {T}
    gas_nd = disc.gas
    ref = disc.ref
    scale = T(field_reference_scale(field, ref))

    if mtype in ("surface_integral", "area_average")
        loc_sum = zero(T)
        loc_area = zero(T)
        @inbounds for k in eachindex(pdata.owned_nodes)
            i = pdata.owned_nodes[k]
            S = SVector{3, T}(
                pdata.owned_normals[1, k],
                pdata.owned_normals[2, k],
                pdata.owned_normals[3, k]
            )
            area = norm(S)
            area <= zero(T) && continue
            n = S / area
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), n, gas_nd)
            loc_sum += val * area
            loc_area += area
        end
        glob_sum = _mpi_sum(loc_sum, comm)
        if mtype == "surface_integral"
            return scale * T(ref.L_ref^2) * glob_sum
        end
        glob_area = _mpi_sum(loc_area, comm)
        return glob_area > zero(T) ? scale * (glob_sum / glob_area) : zero(T)
    elseif mtype in ("surface_min", "surface_max", "surface_ks_min", "surface_ks_max")
        is_max = mtype in ("surface_max", "surface_ks_max")
        loc_ext = is_max ? T(-Inf) : T(Inf)
        @inbounds for k in eachindex(pdata.owned_nodes)
            i = pdata.owned_nodes[k]
            S = SVector{3, T}(
                pdata.owned_normals[1, k],
                pdata.owned_normals[2, k],
                pdata.owned_normals[3, k]
            )
            area = norm(S)
            area <= zero(T) && continue
            n = S / area
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), n, gas_nd)
            loc_ext = is_max ? max(loc_ext, val) : min(loc_ext, val)
        end
        glob_ext = _mpi_extrema(loc_ext, is_max, comm)
        isfinite(glob_ext) || return zero(T)
        if mtype in ("surface_min", "surface_max")
            return scale * glob_ext
        end

        loc_wexp = zero(T)
        loc_w = zero(T)
        @inbounds for k in eachindex(pdata.owned_nodes)
            i = pdata.owned_nodes[k]
            S = SVector{3, T}(
                pdata.owned_normals[1, k],
                pdata.owned_normals[2, k],
                pdata.owned_normals[3, k]
            )
            area = norm(S)
            area <= zero(T) && continue
            n = S / area
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), n, gas_nd)
            diff = is_max ? (val - glob_ext) : (glob_ext - val)
            loc_wexp += area * exp(ks_rho * diff)
            loc_w += area
        end
        glob_wexp = _mpi_sum(loc_wexp, comm)
        glob_w = _mpi_sum(loc_w, comm)
        glob_w > zero(T) || return zero(T)
        log_term = log(glob_wexp / glob_w) / ks_rho
        return scale * (is_max ? (glob_ext + log_term) : (glob_ext - log_term))
    end
    error("Unsupported surface field monitor type \"$mtype\".")
end

function _evaluate_surface_mass_flow(
        mtype::String,
        field,
        pdata::BoundaryPatchData{T},
        bc,
        bc_pdata,
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
)::T where {T}
    gas_nd = disc.gas
    ref = disc.ref
    m_scale = T(ref.ρ_ref * ref.u_ref * ref.L_ref^2)
    p_mean_out = if bc isa OutletBC && bc.pressure_mode == "average"
        _outlet_mean_pressure_from_U(U, bc_pdata, gas_nd, comm)
    else
        zero(T)
    end

    loc_mdot = zero(T)
    loc_abs_mdot = zero(T)
    loc_weighted = zero(T)

    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        S = SVector{3, T}(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        area = norm(S)
        area <= zero(T) && continue
        n = S / area
        Wi = _load_primitive(U, i, gas_nd)
        dm = _bc_discrete_mass_flux(Wi, S, n, bc, disc.flux, gas_nd, p_mean_out)
        if mtype == "mass_flow"
            loc_mdot += dm
        else
            adm = abs(dm)
            val = evaluate_field(field, Wi, n, gas_nd)
            loc_weighted += adm * val
            loc_abs_mdot += adm
        end
    end

    if mtype == "mass_flow"
        return m_scale * _mpi_sum(loc_mdot, comm)
    end
    glob_weighted = _mpi_sum(loc_weighted, comm)
    glob_abs_mdot = _mpi_sum(loc_abs_mdot, comm)
    scale = T(field_reference_scale(field, ref))
    return glob_abs_mdot > zero(T) ? scale * (glob_weighted / glob_abs_mdot) : zero(T)
end

function _evaluate_surface_force(
        pdata::BoundaryPatchData{T},
        direction::SVector{3, Float64},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
)::T where {T}
    gas_nd = disc.gas
    ref = disc.ref
    n_owned = disc.n_owned
    dnorm = norm(direction)
    dir = SVector{3, T}(direction / dnorm)
    f_scale = T(ref.p_ref * ref.L_ref^2)
    c6 = T(6) / T(8)
    c1 = T(1) / T(8)
    third = one(T) / T(3)

    loc_force = zero(T)
    @inbounds for f in eachindex(pdata.face_v1)
        v1 = pdata.face_v1[f]
        v2 = pdata.face_v2[f]
        v3 = pdata.face_v3[f]
        af = SVector{3, T}(
            pdata.face_areas[1, f],
            pdata.face_areas[2, f],
            pdata.face_areas[3, f]
        )
        da = third * dot(af, dir)
        p1 = pressure(_load_U(U, v1), gas_nd)
        p2 = pressure(_load_U(U, v2), gas_nd)
        p3 = pressure(_load_U(U, v3), gas_nd)
        if v1 <= n_owned
            loc_force += (c6 * p1 + c1 * (p2 + p3)) * da
        end
        if v2 <= n_owned
            loc_force += (c6 * p2 + c1 * (p3 + p1)) * da
        end
        if v3 <= n_owned
            loc_force += (c6 * p3 + c1 * (p1 + p2)) * da
        end
    end
    return f_scale * _mpi_sum(loc_force, comm)
end

"""
    evaluate_monitor(
        rmon::Union{ResolvedSurfaceMonitor, ResolvedVolumeMonitor},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> T

Evaluate a single resolved surface or volume monitor in physical SI units across `comm`.
"""
function evaluate_monitor(
        rmon::ResolvedSurfaceMonitor{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL
)::T where {T}
    mtype = rmon.cfg.monitor_type
    if mtype == "force"
        return _evaluate_surface_force(rmon.pdata, rmon.cfg.direction, U, disc, comm)
    elseif mtype in ("mass_flow", "mass_flow_average")
        return _evaluate_surface_mass_flow(
            mtype, rmon.field, rmon.pdata, rmon.bc, rmon.bc_pdata, U, disc, comm
        )
    else
        return _evaluate_surface_field_stats(
            mtype, rmon.field, rmon.pdata, U, disc, T(rmon.cfg.ks_rho), comm
        )
    end
end

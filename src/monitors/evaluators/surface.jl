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
            S = _patch_normal(pdata, k)
            area = norm(S)
            area <= zero(T) && continue
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), S / area, gas_nd)
            loc_sum += val * area
            loc_area += area
        end
        glob_sum = _mpi_sum(loc_sum, comm)
        if mtype == "surface_integral"
            return scale * T(ref.L_ref^2) * glob_sum
        end
        return _finalize_weighted_mean(glob_sum, _mpi_sum(loc_area, comm), scale)
    elseif mtype in ("surface_min", "surface_max", "surface_ks_min", "surface_ks_max")
        is_max = mtype in ("surface_max", "surface_ks_max")
        loc_ext = is_max ? T(-Inf) : T(Inf)
        @inbounds for k in eachindex(pdata.owned_nodes)
            i = pdata.owned_nodes[k]
            S = _patch_normal(pdata, k)
            area = norm(S)
            area <= zero(T) && continue
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), S / area, gas_nd)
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
            S = _patch_normal(pdata, k)
            area = norm(S)
            area <= zero(T) && continue
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), S / area, gas_nd)
            diff = is_max ? (val - glob_ext) : (glob_ext - val)
            loc_wexp += area * exp(ks_rho * diff)
            loc_w += area
        end
        return _finalize_ks(
            glob_ext, _mpi_sum(loc_wexp, comm), _mpi_sum(loc_w, comm), ks_rho, scale, is_max
        )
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
    loc_weighted = zero(T)

    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        S = _patch_normal(pdata, k)
        area = norm(S)
        area <= zero(T) && continue
        n = S / area
        Wi = _load_primitive(U, i, gas_nd)
        dm = _bc_discrete_mass_flux(Wi, S, n, bc, disc.flux, gas_nd, p_mean_out)
        loc_mdot += dm
        if mtype != "mass_flow"
            # Signed mass-flux weighting (Cumpsty & Horlock 2006): C^∞ smooth across dm = 0
            # and preserves exact flux balance under partial backflow.
            val = evaluate_field(field, Wi, n, gas_nd)
            loc_weighted += dm * val
        end
    end

    glob_mdot = _mpi_sum(loc_mdot, comm)
    if mtype == "mass_flow"
        return m_scale * glob_mdot
    end
    scale = T(field_reference_scale(field, ref))
    return _finalize_weighted_mean(_mpi_sum(loc_weighted, comm), glob_mdot, scale)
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
    # Linearly-exact median-dual boundary pressure quadrature
    # (Blazek 2015 Eq. 8.13; Nishikawa 2015), consistent with `SlipWallBC`.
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
        p1 = pressure(_load_state(U, v1), gas_nd)
        p2 = pressure(_load_state(U, v2), gas_nd)
        p3 = pressure(_load_state(U, v3), gas_nd)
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

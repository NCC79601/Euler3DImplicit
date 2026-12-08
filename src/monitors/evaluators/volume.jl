function _evaluate_volume_monitor(
        rmon::ResolvedVolumeMonitor,
        vols::AbstractVector{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL
)::T where {T}
    mtype = rmon.cfg.monitor_type
    field = rmon.field
    gas_nd = disc.gas
    ref = disc.ref
    n_owned = disc.n_owned
    n_zero = zero(SVector{3, T})
    scale = T(field_reference_scale(field, ref))

    if mtype in ("volume_integral", "volume_average")
        loc_sum = zero(T)
        loc_vol = zero(T)
        @inbounds for i in 1:n_owned
            vi = vols[i]
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), n_zero, gas_nd)
            loc_sum += val * vi
            loc_vol += vi
        end
        glob_sum = _mpi_sum(loc_sum, comm)
        if mtype == "volume_integral"
            return scale * T(ref.L_ref^3) * glob_sum
        end
        return _finalize_weighted_mean(glob_sum, _mpi_sum(loc_vol, comm), scale)
    elseif mtype in ("volume_min", "volume_max", "volume_ks_min", "volume_ks_max")
        is_max = mtype in ("volume_max", "volume_ks_max")
        loc_ext = is_max ? T(-Inf) : T(Inf)
        @inbounds for i in 1:n_owned
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), n_zero, gas_nd)
            loc_ext = is_max ? max(loc_ext, val) : min(loc_ext, val)
        end
        glob_ext = _mpi_extrema(loc_ext, is_max, comm)
        isfinite(glob_ext) || return zero(T)
        if mtype in ("volume_min", "volume_max")
            return scale * glob_ext
        end

        ks_rho = T(rmon.cfg.ks_rho)
        loc_wexp = zero(T)
        loc_w = zero(T)
        @inbounds for i in 1:n_owned
            vi = vols[i]
            val = evaluate_field(field, _load_primitive(U, i, gas_nd), n_zero, gas_nd)
            diff = is_max ? (val - glob_ext) : (glob_ext - val)
            loc_wexp += vi * exp(ks_rho * diff)
            loc_w += vi
        end
        return _finalize_ks(
            glob_ext, _mpi_sum(loc_wexp, comm), _mpi_sum(loc_w, comm), ks_rho, scale, is_max
        )
    end
    error("Unsupported volume monitor type \"$mtype\".")
end

function evaluate_monitor(
        rmon::ResolvedVolumeMonitor,
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL
)::T where {T}
    return _evaluate_volume_monitor(rmon, disc.geom.volumes, U, disc, comm)
end

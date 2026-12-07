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
        glob_vol = _mpi_sum(loc_vol, comm)
        return glob_vol > zero(T) ? scale * (glob_sum / glob_vol) : zero(T)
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
        glob_wexp = _mpi_sum(loc_wexp, comm)
        glob_w = _mpi_sum(loc_w, comm)
        glob_w > zero(T) || return zero(T)
        log_term = log(glob_wexp / glob_w) / ks_rho
        return scale * (is_max ? (glob_ext + log_term) : (glob_ext - log_term))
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

function _evaluate_composite(
        rmon::ResolvedCompositeMonitor,
        topo_vals::AbstractVector{T}
)::T where {T}
    cfg = rmon.cfg
    mtype = cfg.monitor_type
    ops = rmon.operand_indices
    if mtype == "linear_combination"
        s = T(cfg.offset)
        @inbounds for k in eachindex(ops)
            s += T(cfg.weights[k]) * topo_vals[ops[k]]
        end
        return s
    elseif mtype == "ratio"
        return topo_vals[ops[1]] / topo_vals[ops[2]]
    elseif mtype == "product"
        p = one(T)
        @inbounds for idx in ops
            p *= topo_vals[idx]
        end
        return p
    elseif mtype == "power"
        return topo_vals[ops[1]]^T(cfg.exponent)
    elseif mtype == "abs"
        return abs(topo_vals[ops[1]])
    end
    error("Unsupported composite monitor type \"$mtype\".")
end

"""
    evaluate_monitors(
        resolved::Vector{Any},
        topo_order::Vector{Int},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Vector{T}

Evaluate all topologically ordered monitors in `resolved` and return a vector aligned with
the user's configured monitor order.
"""
function evaluate_monitors(
        resolved::Vector{Any},
        topo_order::Vector{Int},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL
)::Vector{T} where {T}
    n = length(resolved)
    n == 0 && return T[]
    topo_vals = Vector{T}(undef, n)
    out_vals = Vector{T}(undef, n)

    for k in 1:n
        rmon = resolved[k]
        val = if rmon isa ResolvedCompositeMonitor
            _evaluate_composite(rmon, topo_vals)
        elseif rmon isa ResolvedSurfaceMonitor
            evaluate_monitor(rmon, U, disc, comm)
        elseif rmon isa ResolvedVolumeMonitor
            evaluate_monitor(rmon, U, disc, comm)
        else
            error("Unsupported resolved monitor type $(typeof(rmon)).")
        end
        topo_vals[k] = val
        out_vals[topo_order[k]] = val
    end
    return out_vals
end

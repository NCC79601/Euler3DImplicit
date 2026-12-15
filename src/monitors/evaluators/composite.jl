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
        resolved::AbstractVector{<:AbstractResolvedMonitor},
        topo_order::Vector{Int},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Vector{T}

Evaluate all topologically ordered monitors in `resolved` and return a vector aligned with
the user's configured monitor order.
"""
function evaluate_monitors(
        resolved::AbstractVector{<:AbstractResolvedMonitor},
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

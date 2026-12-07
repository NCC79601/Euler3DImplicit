# Custom forward-mode and reverse-mode AD rules for MPI halo exchange and reductions.

@inline function _pack_forward_return(config::EnzymeRules.FwdConfig, primal, shadow)
    np = EnzymeRules.needs_primal(config)
    ns = EnzymeRules.needs_shadow(config)
    W = EnzymeRules.width(config)
    if !ns
        return np ? primal : nothing
    elseif !np
        return shadow
    elseif W == 1
        return Duplicated(primal, shadow)
    else
        return BatchDuplicated(primal, shadow)
    end
end

@inline function _pack_forward_primal_only(config::EnzymeRules.FwdConfig, primal)
    return EnzymeRules.needs_primal(config) ? primal : nothing
end

# --- halo_exchange! (Forward & Reverse) ---

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{<:EnzymeRules.Annotation},
        data::Const{<:AbstractMatrix{T}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {T}
    res = halo_exchange!(data.val, plan.val, comm.val)
    return _pack_forward_primal_only(config, res)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{<:EnzymeRules.Annotation},
        data::Duplicated{<:AbstractMatrix{T}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {T}
    res = halo_exchange!(data.val, plan.val, comm.val)
    dres = halo_exchange!(data.dval, plan.val, comm.val)
    return _pack_forward_return(config, res, dres)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{<:EnzymeRules.Annotation},
        data::BatchDuplicated{<:AbstractMatrix{T}, W},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {T, W}
    res = halo_exchange!(data.val, plan.val, comm.val)
    dres = map(d -> halo_exchange!(d, plan.val, comm.val), data.dval)
    return _pack_forward_return(config, res, dres)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{<:EnzymeRules.Annotation},
        data::Const{<:AbstractVector{T}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {T}
    res = halo_exchange!(data.val, plan.val, comm.val)
    return _pack_forward_primal_only(config, res)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{<:EnzymeRules.Annotation},
        data::Duplicated{<:AbstractVector{T}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {T}
    res = halo_exchange!(data.val, plan.val, comm.val)
    dres = halo_exchange!(data.dval, plan.val, comm.val)
    return _pack_forward_return(config, res, dres)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{<:EnzymeRules.Annotation},
        data::BatchDuplicated{<:AbstractVector{T}, W},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {T, W}
    res = halo_exchange!(data.val, plan.val, comm.val)
    dres = map(d -> halo_exchange!(d, plan.val, comm.val), data.dval)
    return _pack_forward_return(config, res, dres)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{RT},
        data::Const{<:Union{AbstractMatrix{T}, AbstractVector{T}}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {RT, T}
    res = halo_exchange!(data.val, plan.val, comm.val)
    primal = EnzymeRules.needs_primal(config) ? res : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{RT},
        tape,
        data::Const{<:Union{AbstractMatrix{T}, AbstractVector{T}}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {RT, T}
    return (nothing, nothing, nothing)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{RT},
        data::Duplicated{<:Union{AbstractMatrix{T}, AbstractVector{T}}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {RT, T}
    res = halo_exchange!(data.val, plan.val, comm.val)
    primal = EnzymeRules.needs_primal(config) ? res : nothing
    shadow = EnzymeRules.needs_shadow(config) ? data.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{RT},
        tape,
        data::Duplicated{<:AbstractMatrix{T}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {RT, T}
    halo_accumulate!(data.dval, plan.val, comm.val)
    return (nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(halo_exchange!)},
        ::Type{RT},
        tape,
        data::Duplicated{<:AbstractVector{T}},
        plan::Const{HaloPlan},
        comm::Const{MPI.Comm}
) where {RT, T}
    halo_accumulate!(reshape(data.dval, 1, :), plan.val, comm.val)
    return (nothing, nothing, nothing)
end

# --- _outlet_mean_pressure (Forward & Reverse, supporting active W and/or pdata) ---

function _outlet_mean_pressure_stats(
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        comm::MPI.Comm
)::Tuple{T, T} where {T}
    p_area_loc = zero(T)
    area_loc = zero(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        area = hypot(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        p_area_loc += W[5, i] * area
        area_loc += area
    end
    p_area_glob = _mpi_sum(p_area_loc, comm)
    area_glob = _mpi_sum(area_loc, comm)
    p_mean = area_glob > zero(T) ? p_area_glob / area_glob : zero(T)
    return (p_mean, area_glob)
end

function _outlet_mean_pressure_fwd_tangent(
        W_val::AbstractMatrix{T},
        dW_val::Union{Nothing, AbstractMatrix{T}},
        pdata_val::BoundaryPatchData{T},
        dpdata_val::Union{Nothing, BoundaryPatchData{T}},
        p_mean::T,
        area_glob::T,
        comm::MPI.Comm
)::T where {T}
    area_glob > zero(T) || return zero(T)
    dnum_loc = zero(T)
    darea_loc = zero(T)
    @inbounds for k in eachindex(pdata_val.owned_nodes)
        i = pdata_val.owned_nodes[k]
        sx, sy, sz = pdata_val.owned_normals[1, k], pdata_val.owned_normals[2, k],
        pdata_val.owned_normals[3, k]
        area = hypot(sx, sy, sz)
        area <= zero(T) && continue
        if dW_val !== nothing
            dnum_loc += dW_val[5, i] * area
        end
        if dpdata_val !== nothing
            dsx, dsy, dsz = dpdata_val.owned_normals[1, k],
            dpdata_val.owned_normals[2, k], dpdata_val.owned_normals[3, k]
            darea = (sx * dsx + sy * dsy + sz * dsz) / area
            dnum_loc += W_val[5, i] * darea
            darea_loc += darea
        end
    end
    dnum_glob = _mpi_sum(dnum_loc, comm)
    darea_glob = _mpi_sum(darea_loc, comm)
    return (dnum_glob - p_mean * darea_glob) / area_glob
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_outlet_mean_pressure)},
        ::Type{<:EnzymeRules.Annotation},
        W::Union{Const{<:AbstractMatrix{T}}, Duplicated{<:AbstractMatrix{T}}},
        pdata::Union{Const{BoundaryPatchData{T}}, Duplicated{BoundaryPatchData{T}}},
        comm::Const{MPI.Comm}
) where {T}
    p_mean, area_glob = _outlet_mean_pressure_stats(W.val, pdata.val, comm.val)
    if W isa Const && pdata isa Const
        return _pack_forward_primal_only(config, p_mean)
    end
    dp = if EnzymeRules.needs_shadow(config)
        _outlet_mean_pressure_fwd_tangent(
            W.val,
            W isa Duplicated ? W.dval : nothing,
            pdata.val,
            pdata isa Duplicated ? pdata.dval : nothing,
            p_mean,
            area_glob,
            comm.val
        )
    else
        zero(T)
    end
    return _pack_forward_return(config, p_mean, dp)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_outlet_mean_pressure)},
        ::Type{<:EnzymeRules.Annotation},
        W::BatchDuplicated{<:AbstractMatrix{T}, K},
        pdata::Const{BoundaryPatchData{T}},
        comm::Const{MPI.Comm}
) where {T, K}
    p = EnzymeRules.needs_primal(config) ?
        _outlet_mean_pressure(W.val, pdata.val, comm.val) : zero(T)
    dp = EnzymeRules.needs_shadow(config) ?
         map(dW -> _outlet_mean_pressure(dW, pdata.val, comm.val), W.dval) :
         ntuple(_ -> zero(T), Val(K))
    return _pack_forward_return(config, p, dp)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(_outlet_mean_pressure)},
        ::Type{RT},
        W::Union{Const{<:AbstractMatrix{T}}, Duplicated{<:AbstractMatrix{T}}},
        pdata::Union{Const{BoundaryPatchData{T}}, Duplicated{BoundaryPatchData{T}}},
        comm::Const{MPI.Comm}
) where {RT, T}
    p_mean, area_glob = _outlet_mean_pressure_stats(W.val, pdata.val, comm.val)
    primal = EnzymeRules.needs_primal(config) ? p_mean : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, (p_mean, area_glob))
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(_outlet_mean_pressure)},
        dret,
        tape,
        W::Union{Const{<:AbstractMatrix{T}}, Duplicated{<:AbstractMatrix{T}}},
        pdata::Union{Const{BoundaryPatchData{T}}, Duplicated{BoundaryPatchData{T}}},
        comm::Const{MPI.Comm}
) where {T}
    p_mean, area_glob = tape
    if area_glob > zero(T) && dret isa Active
        dp_glob = _mpi_sum(T(dret.val), comm.val)
        inv_area = dp_glob / area_glob
        pd = pdata.val
        @inbounds for k in eachindex(pd.owned_nodes)
            i = pd.owned_nodes[k]
            sx, sy, sz = pd.owned_normals[1, k], pd.owned_normals[2, k],
            pd.owned_normals[3, k]
            area = hypot(sx, sy, sz)
            area <= zero(T) && continue
            if W isa Duplicated
                W.dval[5, i] += inv_area * area
            end
            if pdata isa Duplicated
                coef = inv_area * (W.val[5, i] - p_mean) / area
                pdata.dval.owned_normals[1, k] += coef * sx
                pdata.dval.owned_normals[2, k] += coef * sy
                pdata.dval.owned_normals[3, k] += coef * sz
            end
        end
    end
    return (nothing, nothing, nothing)
end

# --- _mpi_sum & _mpi_extrema (Forward & Reverse) ---

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_mpi_sum)},
        ::Type{<:EnzymeRules.Annotation},
        val::Const{T},
        comm::Const{MPI.Comm}
) where {T}
    p = EnzymeRules.needs_primal(config) ? _mpi_sum(val.val, comm.val) : zero(T)
    return _pack_forward_primal_only(config, p)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_mpi_sum)},
        ::Type{<:EnzymeRules.Annotation},
        val::Duplicated{T},
        comm::Const{MPI.Comm}
) where {T}
    p = EnzymeRules.needs_primal(config) ? _mpi_sum(val.val, comm.val) : zero(T)
    dp = EnzymeRules.needs_shadow(config) ? _mpi_sum(val.dval, comm.val) : zero(T)
    return _pack_forward_return(config, p, dp)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_mpi_sum)},
        ::Type{<:EnzymeRules.Annotation},
        val::BatchDuplicated{T, K},
        comm::Const{MPI.Comm}
) where {T, K}
    p = EnzymeRules.needs_primal(config) ? _mpi_sum(val.val, comm.val) : zero(T)
    dp = EnzymeRules.needs_shadow(config) ?
         map(dv -> _mpi_sum(dv, comm.val), val.dval) : ntuple(_ -> zero(T), Val(K))
    return _pack_forward_return(config, p, dp)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(_mpi_sum)},
        ::Type{RT},
        val::Union{Const{T}, Active{T}},
        comm::Const{MPI.Comm}
) where {RT, T}
    p = EnzymeRules.needs_primal(config) ? _mpi_sum(val.val, comm.val) : nothing
    return EnzymeRules.AugmentedReturn(p, nothing, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(_mpi_sum)},
        dret,
        tape,
        val::Union{Const{T}, Active{T}},
        comm::Const{MPI.Comm}
) where {T}
    dval = if val isa Active
        dret isa Active ? _mpi_sum(T(dret.val), comm.val) : zero(T)
    else
        nothing
    end
    return (dval, nothing)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_mpi_extrema)},
        ::Type{<:EnzymeRules.Annotation},
        val::Const{T},
        is_max::Const{Bool},
        comm::Const{MPI.Comm}
) where {T}
    p = EnzymeRules.needs_primal(config) ? _mpi_extrema(val.val, is_max.val, comm.val) :
        zero(T)
    return _pack_forward_primal_only(config, p)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_mpi_extrema)},
        ::Type{<:EnzymeRules.Annotation},
        val::Duplicated{T},
        is_max::Const{Bool},
        comm::Const{MPI.Comm}
) where {T}
    p = EnzymeRules.needs_primal(config) ? _mpi_extrema(val.val, is_max.val, comm.val) :
        zero(T)
    return _pack_forward_return(config, p, zero(T))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_mpi_extrema)},
        ::Type{<:EnzymeRules.Annotation},
        val::BatchDuplicated{T, K},
        is_max::Const{Bool},
        comm::Const{MPI.Comm}
) where {T, K}
    p = EnzymeRules.needs_primal(config) ? _mpi_extrema(val.val, is_max.val, comm.val) :
        zero(T)
    return _pack_forward_return(config, p, ntuple(_ -> zero(T), Val(K)))
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(_mpi_extrema)},
        ::Type{RT},
        val::Union{Const{T}, Active{T}},
        is_max::Const{Bool},
        comm::Const{MPI.Comm}
) where {RT, T}
    p = EnzymeRules.needs_primal(config) ? _mpi_extrema(val.val, is_max.val, comm.val) :
        nothing
    return EnzymeRules.AugmentedReturn(p, nothing, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(_mpi_extrema)},
        dret,
        tape,
        val::Union{Const{T}, Active{T}},
        is_max::Const{Bool},
        comm::Const{MPI.Comm}
) where {T}
    return (val isa Active ? zero(T) : nothing, nothing, nothing)
end

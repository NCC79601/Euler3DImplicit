# Custom forward-mode and reverse-mode AD rules for MPI halo exchange.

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

# Custom forward-mode AD rules for MPI halo exchange and boundary reductions.
# Note: `halo_accumulate!` in `parallel/comm.jl` already provides the exact linear transpose
# needed when implementing reverse-mode `EnzymeRules.augmented_primal`/`reverse`.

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

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_outlet_mean_pressure)},
        ::Type{<:EnzymeRules.Annotation},
        W::Const{<:AbstractMatrix{T}},
        pdata::Const{BoundaryPatchData{T}},
        comm::Const{MPI.Comm}
) where {T}
    p = EnzymeRules.needs_primal(config) ?
        _outlet_mean_pressure(W.val, pdata.val, comm.val) : zero(T)
    return _pack_forward_primal_only(config, p)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(_outlet_mean_pressure)},
        ::Type{<:EnzymeRules.Annotation},
        W::Duplicated{<:AbstractMatrix{T}},
        pdata::Const{BoundaryPatchData{T}},
        comm::Const{MPI.Comm}
) where {T}
    p = EnzymeRules.needs_primal(config) ?
        _outlet_mean_pressure(W.val, pdata.val, comm.val) : zero(T)
    dp = EnzymeRules.needs_shadow(config) ?
         _outlet_mean_pressure(W.dval, pdata.val, comm.val) : zero(T)
    return _pack_forward_return(config, p, dp)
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

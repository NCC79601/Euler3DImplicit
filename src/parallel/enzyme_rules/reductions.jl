# Custom forward-mode and reverse-mode AD rules for scalar MPI reductions.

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

"""
    AdjointLinearOperator{T, SD, P}

Matrix-free transpose Jacobian-vector product operator evaluating either
`A(U)ᵀ v = (V/Δτ + (∂R/∂U)ᵀ) v` or the right-preconditioned action `A(U)ᵀ P⁻ᵀ v` via
`Enzyme.Reverse` AD and custom reverse MPI `EnzymeRules`.
"""
struct AdjointLinearOperator{T <: AbstractFloat, SD <: SpatialDiscretization{T}, P}
    U::Matrix{T}
    Δτ::Vector{T}
    disc::SD
    ws::ResidualWorkspace{T}
    dws::ResidualWorkspace{T}
    R_buf::Matrix{T}
    dR_buf::Matrix{T}
    dU_buf::Matrix{T}
    z_buf::Vector{T}
    prec::P
    comm::MPI.Comm
    order::Int
    include_time_term::Bool
    exchange_halo::Bool
    freeze_limiter::Bool
    eval_count::Base.RefValue{Int}
end

function AdjointLinearOperator(
        U::Matrix{T},
        Δτ::Vector{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T};
        prec = nothing,
        comm::MPI.Comm = MPI.COMM_NULL,
        order::Int = disc.accuracy_order,
        include_time_term::Bool = false,
        exchange_halo::Bool = true,
        freeze_limiter::Bool = false
) where {T <: AbstractFloat}
    n_owned = disc.n_owned
    n_local = disc.n_local
    return AdjointLinearOperator(
        U,
        Δτ,
        disc,
        ws,
        ResidualWorkspace{T}(n_local),
        zeros(T, 5, n_owned),
        zeros(T, 5, n_owned),
        zeros(T, 5, n_local),
        zeros(T, 5 * n_owned),
        prec,
        comm,
        order,
        include_time_term,
        exchange_halo,
        freeze_limiter,
        Ref(0)
    )
end

Base.size(op::AdjointLinearOperator) = (5 * op.disc.n_owned, 5 * op.disc.n_owned)
Base.size(op::AdjointLinearOperator, d::Int) = d in (1, 2) ? 5 * op.disc.n_owned : 1
Base.eltype(::Type{<:AdjointLinearOperator{T}}) where {T} = T
Base.eltype(::AdjointLinearOperator{T}) where {T} = T
Base.ndims(::AdjointLinearOperator) = 2

function KrylovGmresWorkspace(
        op::AdjointLinearOperator{T},
        adj_cfg::AdjointSolverConfig
) where {T <: AbstractFloat}
    return KrylovGmresWorkspace(T, op.disc.n_owned, op.comm, adj_cfg.restart)
end

function KrylovBicgstabWorkspace(op::AdjointLinearOperator{T}) where {T <: AbstractFloat}
    return KrylovBicgstabWorkspace(T, op.disc.n_owned, op.comm)
end

"""
    compute_vjp!(
        w::AbstractVector{T},
        op::AdjointLinearOperator{T},
        v::AbstractVector{T};
        apply_prec::Bool = (op.prec !== nothing),
    ) -> AbstractVector{T}

Evaluate `w = (V/Δτ + (∂R/∂U)ᵀ) z`, where `z = P⁻ᵀ v` when `apply_prec` is `true` and
`z = v` otherwise.
"""
function compute_vjp!(
        w::AbstractVector{T},
        op::AdjointLinearOperator{T},
        v::AbstractVector{T};
        apply_prec::Bool = (op.prec !== nothing)
) where {T}
    op.eval_count[] += 1
    n_owned = op.disc.n_owned
    n_vec = 5 * n_owned

    if apply_prec && op.prec !== nothing
        ldiv!(op.z_buf, op.prec, v)
    else
        copyto!(op.z_buf, 1, v, 1, n_vec)
    end

    @inbounds for i in 1:n_owned
        off = 5 * (i - 1)
        for q in 1:5
            op.dR_buf[q, i] = op.z_buf[off + q]
        end
    end
    fill!(op.dU_buf, zero(T))
    _zero_workspace!(op.dws)

    Enzyme.autodiff(
        Reverse,
        _residual_kernel!,
        Const,
        Duplicated(op.R_buf, op.dR_buf),
        Duplicated(op.U, op.dU_buf),
        Const(op.disc),
        Duplicated(op.ws, op.dws),
        Const(op.comm),
        Const(op.order),
        Const(op.exchange_halo),
        Const(op.freeze_limiter)
    )

    if op.include_time_term
        vols = op.disc.geom.volumes
        Δτ = op.Δτ
        @inbounds for i in 1:n_owned
            c = vols[i] / Δτ[i]
            off = 5 * (i - 1)
            for q in 1:5
                w[off + q] = c * op.z_buf[off + q] + op.dU_buf[q, i]
            end
        end
    else
        @inbounds for i in 1:n_owned
            off = 5 * (i - 1)
            for q in 1:5
                w[off + q] = op.dU_buf[q, i]
            end
        end
    end
    return w
end

function LinearAlgebra.mul!(
        w::MPIVector{T},
        op::AdjointLinearOperator{T},
        v::MPIVector{T}
) where {T}
    compute_vjp!(w.data, op, v.data)
    return w
end

function LinearAlgebra.mul!(
        w::AbstractVector{T},
        op::AdjointLinearOperator{T},
        v::AbstractVector{T}
) where {T}
    compute_vjp!(w, op, v)
    return w
end

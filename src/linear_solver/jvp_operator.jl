function _residual_kernel!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm,
        order::Int,
        exchange_halo::Bool,
        freeze_limiter::Bool
) where {T}
    if order == 1
        compute_residual_1st!(R, U, disc, ws, comm; exchange_halo = exchange_halo)
    else
        compute_residual_2nd!(
            R, U, disc, ws, comm; exchange_halo = exchange_halo,
            freeze_limiter = freeze_limiter
        )
    end
    return nothing
end

"""
    JFNKLinearOperator{T, SD, P}

Matrix-free Jacobian-vector product operator evaluating either the unpreconditioned action
`A(U) v = (V/Δτ + ∂R/∂U) v` or the fused right-preconditioned action `A(U) P⁻¹ v`
via `Enzyme` forward-mode AD and custom MPI `EnzymeRules`.
"""
struct JFNKLinearOperator{T <: AbstractFloat, SD <: SpatialDiscretization{T}, P}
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
    order::Base.RefValue{Int}
    include_time_term::Bool
    exchange_halo::Bool
    freeze_limiter::Base.RefValue{Bool}
    eval_count::Base.RefValue{Int}
end

function JFNKLinearOperator(
        U::Matrix{T},
        Δτ::Vector{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T};
        prec = nothing,
        comm::MPI.Comm = MPI.COMM_NULL,
        order::Int = disc.accuracy_order,
        include_time_term::Bool = true,
        exchange_halo::Bool = true,
        freeze_limiter::Bool = false
) where {T <: AbstractFloat}
    n_owned = disc.n_owned
    n_local = disc.n_local
    return JFNKLinearOperator(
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
        Ref(order),
        include_time_term,
        exchange_halo,
        Ref(freeze_limiter),
        Ref(0)
    )
end

Base.size(op::JFNKLinearOperator) = (5 * op.disc.n_owned, 5 * op.disc.n_owned)
Base.size(op::JFNKLinearOperator, d::Int) = d in (1, 2) ? 5 * op.disc.n_owned : 1
Base.eltype(::Type{<:JFNKLinearOperator{T}}) where {T} = T
Base.eltype(::JFNKLinearOperator{T}) where {T} = T
Base.ndims(::JFNKLinearOperator) = 2

"""
    compute_jvp!(
        w::AbstractVector{T},
        op::JFNKLinearOperator{T},
        v::AbstractVector{T};
        apply_prec::Bool = (op.prec !== nothing),
    ) -> AbstractVector{T}

Compute `w = (V/Δτ + ∂R/∂U) z`, where `z = P⁻¹ v` when `apply_prec` is `true` and
`z = v` otherwise.
"""
function compute_jvp!(
        w::AbstractVector{T},
        op::JFNKLinearOperator{T},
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

    @inbounds for idx in 1:n_vec
        op.dU_buf[idx] = op.z_buf[idx]
    end
    fill!(op.dR_buf, zero(T))
    freeze = op.freeze_limiter[]
    freeze && fill!(op.dws.Ψ, zero(T))

    Enzyme.autodiff(
        Forward,
        _residual_kernel!,
        Const,
        Duplicated(op.R_buf, op.dR_buf),
        Duplicated(op.U, op.dU_buf),
        Const(op.disc),
        Duplicated(op.ws, op.dws),
        Const(op.comm),
        Const(op.order[]),
        Const(op.exchange_halo),
        Const(freeze)
    )

    if op.include_time_term
        vols = op.disc.geom.volumes
        Δτ = op.Δτ
        @inbounds for i in 1:n_owned
            c = vols[i] / Δτ[i]
            off = 5 * (i - 1)
            for q in 1:5
                w[off + q] = c * op.z_buf[off + q] + op.dR_buf[q, i]
            end
        end
    else
        @inbounds for i in 1:n_owned
            off = 5 * (i - 1)
            for q in 1:5
                w[off + q] = op.dR_buf[q, i]
            end
        end
    end
    return w
end

function LinearAlgebra.mul!(
        w::MPIVector{T},
        op::JFNKLinearOperator{T},
        v::MPIVector{T}
) where {T}
    compute_jvp!(w.data, op, v.data)
    return w
end

function LinearAlgebra.mul!(
        w::AbstractVector{T},
        op::JFNKLinearOperator{T},
        v::AbstractVector{T}
) where {T}
    compute_jvp!(w, op, v)
    return w
end

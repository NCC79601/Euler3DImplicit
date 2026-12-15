@inline function _comm_bufs(
        ::Type{Float64},
        prealloc::Vector{Vector{Float64}},
        indices::Vector{Vector{Int}},
        n_comp::Int
)::Vector{Vector{Float64}}
    @inbounds for i in eachindex(indices)
        need = n_comp * length(indices[i])
        buf = prealloc[i]
        length(buf) < need && resize!(buf, need)
    end
    return prealloc
end

function _comm_bufs(
        ::Type{T},
        ::Vector{Vector{Float64}},
        indices::Vector{Vector{Int}},
        n_comp::Int
)::Vector{Vector{T}} where {T}
    return [Vector{T}(undef, n_comp * length(idx)) for idx in indices]
end

function _mpi_halo_exchange!(
        data::AbstractMatrix{T},
        plan::HaloPlan,
        comm::MPI.Comm,
        n_comp::Int,
        n_recv::Int,
        n_send::Int
) where {T}
    tag = 101
    recv_bufs = _comm_bufs(T, plan.recv_bufs, plan.recv_indices, n_comp)
    send_bufs = _comm_bufs(T, plan.send_bufs, plan.send_indices, n_comp)
    reqs = Vector{MPI.Request}(undef, n_recv + n_send)

    for i in 1:n_recv
        need = n_comp * length(plan.recv_indices[i])
        reqs[i] = MPI.Irecv!(
            view(recv_bufs[i], 1:need), comm; source = plan.recv_ranks[i], tag = tag
        )
    end
    for i in 1:n_send
        sidx = plan.send_indices[i]
        need = n_comp * length(sidx)
        sbuf = send_bufs[i]
        @inbounds for (col, src) in enumerate(sidx)
            off = (col - 1) * n_comp
            for c in 1:n_comp
                sbuf[off + c] = data[c, src]
            end
        end
        reqs[n_recv + i] = MPI.Isend(
            view(sbuf, 1:need), comm; dest = plan.send_ranks[i], tag = tag
        )
    end

    MPI.Waitall(reqs)

    for i in 1:n_recv
        ridx = plan.recv_indices[i]
        rbuf = recv_bufs[i]
        @inbounds for (col, dst) in enumerate(ridx)
            off = (col - 1) * n_comp
            for c in 1:n_comp
                data[c, dst] = rbuf[off + c]
            end
        end
    end
    return data
end

"""
    halo_exchange!(data::AbstractMatrix{T}, plan::HaloPlan, comm::MPI.Comm) where {T}

Populate all local halo and periodic-ghost columns (`n_owned+1:n_local`) of `data`
(`n_comp × n_local`) from their owning ranks via local periodic copies and non-blocking
MPI point-to-point communication (reusing pre-allocated `HaloPlan` buffers for `Float64`).
"""
function halo_exchange!(
        data::AbstractMatrix{T},
        plan::HaloPlan,
        comm::MPI.Comm
) where {T}
    n_comp = size(data, 1)
    size(data, 2) == plan.n_local || throw(
        DimensionMismatch("Expected $(plan.n_local) columns in `data`, got $(size(data, 2))."),
    )

    # Local same-rank periodic ghost copies.
    @inbounds for k in eachindex(plan.local_src_indices)
        src = plan.local_src_indices[k]
        dst = plan.local_dst_indices[k]
        for c in 1:n_comp
            data[c, dst] = data[c, src]
        end
    end

    n_recv = length(plan.recv_ranks)
    n_send = length(plan.send_ranks)
    (n_recv == 0 && n_send == 0) && return data
    return _mpi_halo_exchange!(data, plan, comm, n_comp, n_recv, n_send)
end

"""
    halo_exchange!(data::AbstractVector{T}, plan::HaloPlan, comm::MPI.Comm) where {T}

Scalar-per-node convenience wrapper around `halo_exchange!` for length-`n_local` vectors.
"""
function halo_exchange!(
        data::AbstractVector{T},
        plan::HaloPlan,
        comm::MPI.Comm
) where {T}
    halo_exchange!(reshape(data, 1, :), plan, comm)
    return data
end

function _mpi_halo_accumulate!(
        adj_data::AbstractMatrix{T},
        plan::HaloPlan,
        comm::MPI.Comm,
        n_comp::Int,
        n_recv::Int,
        n_send::Int
) where {T}
    # Reverse direction: ranks that received in forward pass now send their halo adjoints
    # back to the forward senders, reusing `recv_bufs` as send and `send_bufs` as recv.
    tag = 102
    adj_recv_bufs = _comm_bufs(T, plan.send_bufs, plan.send_indices, n_comp)
    adj_send_bufs = _comm_bufs(T, plan.recv_bufs, plan.recv_indices, n_comp)
    reqs = Vector{MPI.Request}(undef, n_recv + n_send)

    for i in 1:n_send
        need = n_comp * length(plan.send_indices[i])
        reqs[i] = MPI.Irecv!(
            view(adj_recv_bufs[i], 1:need), comm; source = plan.send_ranks[i], tag = tag
        )
    end
    for i in 1:n_recv
        ridx = plan.recv_indices[i]
        need = n_comp * length(ridx)
        sbuf = adj_send_bufs[i]
        @inbounds for (col, dst) in enumerate(ridx)
            off = (col - 1) * n_comp
            for c in 1:n_comp
                sbuf[off + c] = adj_data[c, dst]
                adj_data[c, dst] = zero(T)
            end
        end
        reqs[n_send + i] = MPI.Isend(
            view(sbuf, 1:need), comm; dest = plan.recv_ranks[i], tag = tag
        )
    end

    MPI.Waitall(reqs)

    for i in 1:n_send
        sidx = plan.send_indices[i]
        rbuf = adj_recv_bufs[i]
        @inbounds for (col, src) in enumerate(sidx)
            off = (col - 1) * n_comp
            for c in 1:n_comp
                adj_data[c, src] += rbuf[off + c]
            end
        end
    end
    return adj_data
end

"""
    halo_accumulate!(adj_data::AbstractMatrix{T}, plan::HaloPlan, comm::MPI.Comm) where {T}

Adjoint (linear transpose) of `halo_exchange!`: gathers shadow/adjoint derivatives from
halo and periodic-ghost columns back to their owning columns via `+=`, and zeroes the
received halo/ghost slots.
"""
function halo_accumulate!(
        adj_data::AbstractMatrix{T},
        plan::HaloPlan,
        comm::MPI.Comm
) where {T}
    n_comp = size(adj_data, 1)
    size(adj_data, 2) == plan.n_local || throw(
        DimensionMismatch(
        "Expected $(plan.n_local) columns in `adj_data`, got $(size(adj_data, 2)).",
    ),
    )

    # Accumulate local periodic ghosts back to owned source columns and zero ghosts.
    @inbounds for k in eachindex(plan.local_src_indices)
        src = plan.local_src_indices[k]
        dst = plan.local_dst_indices[k]
        for c in 1:n_comp
            adj_data[c, src] += adj_data[c, dst]
            adj_data[c, dst] = zero(T)
        end
    end

    n_recv = length(plan.recv_ranks)
    n_send = length(plan.send_ranks)
    (n_recv == 0 && n_send == 0) && return adj_data
    return _mpi_halo_accumulate!(adj_data, plan, comm, n_comp, n_recv, n_send)
end

@inline function _mpi_sum(val::T, comm::MPI.Comm)::T where {T}
    comm == MPI.COMM_NULL && return val
    return MPI.Allreduce(val, +, comm)
end

@inline function _mpi_extrema(val::T, is_max::Bool, comm::MPI.Comm)::T where {T}
    comm == MPI.COMM_NULL && return val
    return MPI.Allreduce(val, is_max ? max : min, comm)
end

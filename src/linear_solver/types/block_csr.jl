"""
    BlockCSRMatrix{T<:AbstractFloat}

0-overlap Restricted Additive Schwarz (RAS) sparse matrix with `5 × 5` static dense
blocks (`SMatrix{5, 5, T, 25}`) stored in row-major CSR order with ascending column
indices per row and direct diagonal block pointers `diag_ptr`.
"""
struct BlockCSRMatrix{T <: AbstractFloat}
    n_blocks::Int
    row_ptr::Vector{Int}
    col_idx::Vector{Int}
    diag_ptr::Vector{Int}
    blocks::Vector{SMatrix{5, 5, T, 25}}
end

function Base.show(io::IO, A::BlockCSRMatrix{T}) where {T}
    print(
        io,
        "BlockCSRMatrix{",
        T,
        "}(n_blocks=",
        A.n_blocks,
        ", nnz_blocks=",
        length(A.blocks),
        ", dofs=",
        5 * A.n_blocks,
        ")"
    )
end

"""
    build_block_csr_pattern(topo::DualTopology, n_owned::Int) -> BlockCSRMatrix{Float64}

Construct a zero-initialized `BlockCSRMatrix{Float64}` matching the owned 1-ring graph
(`1:n_owned`) of `topo`.
"""
function build_block_csr_pattern(topo::DualTopology, n_owned::Int)::BlockCSRMatrix{Float64}
    row_ptr = Vector{Int}(undef, n_owned + 1)
    col_idx = Int[]
    diag_ptr = Vector{Int}(undef, n_owned)
    cols_buf = Int[]

    row_ptr[1] = 1
    @inbounds for i in 1:n_owned
        empty!(cols_buf)
        push!(cols_buf, i)
        r_start = topo.node_edge_offsets[i]
        r_end = topo.node_edge_offsets[i + 1] - 1
        for pos in r_start:r_end
            j = topo.node_neighbors[pos]
            j <= n_owned && push!(cols_buf, j)
        end
        sort!(cols_buf)
        unique!(cols_buf)

        base = length(col_idx)
        for (offset, c) in enumerate(cols_buf)
            push!(col_idx, c)
            if c == i
                diag_ptr[i] = base + offset
            end
        end
        row_ptr[i + 1] = length(col_idx) + 1
    end

    nnz_blocks = length(col_idx)
    blocks = zeros(SMatrix{5, 5, Float64, 25}, nnz_blocks)
    return BlockCSRMatrix{Float64}(n_owned, row_ptr, col_idx, diag_ptr, blocks)
end

@inline function _find_block_ptr(A::BlockCSRMatrix, row::Int, col::Int)::Int
    @inbounds begin
        lo = A.row_ptr[row]
        hi = A.row_ptr[row + 1] - 1
        p = searchsortedfirst(A.col_idx, col, lo, hi, Base.Order.Forward)
        p <= hi && A.col_idx[p] == col ||
            error("Block entry ($row, $col) missing from BlockCSRMatrix sparsity pattern.")
        return p
    end
end

"""
    zero_blocks!(A::BlockCSRMatrix{T})

Zero all `5 × 5` block entries of `A` in-place while preserving sparsity metadata.
"""
function zero_blocks!(A::BlockCSRMatrix{T}) where {T}
    fill!(A.blocks, zero(SMatrix{5, 5, T, 25}))
    return A
end

@inline function _block_vec_load(x::AbstractVector{T}, block_idx::Int)::SVector{
        5, T} where {T}
    off = 5 * (block_idx - 1)
    @inbounds return SVector{5, T}(
        x[off + 1],
        x[off + 2],
        x[off + 3],
        x[off + 4],
        x[off + 5]
    )
end

@inline function _block_vec_store!(
        y::AbstractVector{T},
        block_idx::Int,
        v::SVector{5, T}
) where {T}
    off = 5 * (block_idx - 1)
    @inbounds begin
        y[off + 1] = v[1]
        y[off + 2] = v[2]
        y[off + 3] = v[3]
        y[off + 4] = v[4]
        y[off + 5] = v[5]
    end
    return nothing
end

"""
    block_matvec!(y::AbstractVector{T}, A::BlockCSRMatrix{T}, x::AbstractVector{T})

Compute `y = A * x` in-place using `5 × 5` static block arithmetic with zero allocation.
"""
function block_matvec!(
        y::AbstractVector{T},
        A::BlockCSRMatrix{T},
        x::AbstractVector{T}
) where {T}
    z5 = zero(SVector{5, T})
    @inbounds for i in 1:(A.n_blocks)
        yi = z5
        for p in (A.row_ptr[i]):(A.row_ptr[i + 1] - 1)
            j = A.col_idx[p]
            yi += A.blocks[p] * _block_vec_load(x, j)
        end
        _block_vec_store!(y, i, yi)
    end
    return y
end

function LinearAlgebra.mul!(
        y::AbstractVector{T},
        A::BlockCSRMatrix{T},
        x::AbstractVector{T}
) where {T}
    return block_matvec!(y, A, x)
end

"""
    transpose_block_csr!(AT::BlockCSRMatrix{T}, A::BlockCSRMatrix{T}) -> BlockCSRMatrix{T}

Fill `AT` in-place with the block transpose `Aᵀ` assuming `AT` shares the structurally
symmetric sparsity pattern of `A`.
"""
function transpose_block_csr!(
        AT::BlockCSRMatrix{T},
        A::BlockCSRMatrix{T}
)::BlockCSRMatrix{T} where {T}
    AT.n_blocks == A.n_blocks || throw(
        DimensionMismatch("Expected AT.n_blocks == A.n_blocks ($(AT.n_blocks) vs $(A.n_blocks))."),
    )
    @inbounds for i in 1:(A.n_blocks)
        for p in (A.row_ptr[i]):(A.row_ptr[i + 1] - 1)
            j = A.col_idx[p]
            pt = _find_block_ptr(AT, j, i)
            AT.blocks[pt] = transpose(A.blocks[p])
        end
    end
    return AT
end

"""
    transpose_block_csr(A::BlockCSRMatrix{T}) -> BlockCSRMatrix{T}

Allocate and return the block transpose `Aᵀ` of structurally symmetric `BlockCSRMatrix` `A`.
"""
function transpose_block_csr(A::BlockCSRMatrix{T})::BlockCSRMatrix{T} where {T}
    AT = BlockCSRMatrix{T}(
        A.n_blocks,
        copy(A.row_ptr),
        copy(A.col_idx),
        copy(A.diag_ptr),
        Vector{SMatrix{5, 5, T, 25}}(undef, length(A.blocks))
    )
    return transpose_block_csr!(AT, A)
end

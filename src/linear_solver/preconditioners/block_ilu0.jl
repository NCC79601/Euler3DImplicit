"""
    BlockILU0Preconditioner{T<:AbstractFloat}

0-overlap RAS 5×5 point-block ILU(0) preconditioner storing the in-place IKJ block
factorization `M ≈ L * U`, with inverse diagonal blocks `U_{ii}⁻¹` stored directly at
`diag_ptr[i]` for zero-allocation triangular solves.
"""
struct BlockILU0Preconditioner{T <: AbstractFloat}
    lu::BlockCSRMatrix{T}
    y::Vector{SVector{5, T}}
end

function BlockILU0Preconditioner(M::BlockCSRMatrix{T}) where {T <: AbstractFloat}
    lu = BlockCSRMatrix{T}(
        M.n_blocks,
        M.row_ptr,
        M.col_idx,
        M.diag_ptr,
        copy(M.blocks)
    )
    y = Vector{SVector{5, T}}(undef, M.n_blocks)
    return BlockILU0Preconditioner{T}(lu, y)
end

@noinline function _throw_singular_ilu_block(
        i::Int, diag_block::SMatrix{5, 5, T, 25}
) where {T}
    d = Float64(LinearAlgebra.det(diag_block))
    nrm = Float64(norm(diag_block))
    throw(
        ErrorException(
        "BlockILU0 factorization encountered singular or non-finite 5×5 diagonal " *
        "block at local vertex $i (det=$d, norm=$nrm)."
    )
    )
end

"""
    factorize!(ilu::BlockILU0Preconditioner{T}, M::BlockCSRMatrix{T}) -> BlockILU0Preconditioner{T}

Perform in-place IKJ 5×5 point-block ILU(0) factorization of `M` into `ilu`.
Throws an `ErrorException` if any 5×5 diagonal block is singular or yields non-finite
inverse entries.
"""
function factorize!(
        ilu::BlockILU0Preconditioner{T},
        M::BlockCSRMatrix{T}
)::BlockILU0Preconditioner{T} where {T}
    copyto!(ilu.lu.blocks, M.blocks)
    lu = ilu.lu
    n = lu.n_blocks
    row_ptr = lu.row_ptr
    col_idx = lu.col_idx
    diag_ptr = lu.diag_ptr
    blocks = lu.blocks

    @inbounds for i in 1:n
        r_start = row_ptr[i]
        d_i = diag_ptr[i]
        r_end = row_ptr[i + 1] - 1

        for p_ik in r_start:(d_i - 1)
            k = col_idx[p_ik]
            Lik = blocks[p_ik] * blocks[diag_ptr[k]]
            blocks[p_ik] = Lik

            p_kj = diag_ptr[k] + 1
            k_end = row_ptr[k + 1] - 1
            p_ij = p_ik + 1
            while p_kj <= k_end && p_ij <= r_end
                col_k = col_idx[p_kj]
                col_i = col_idx[p_ij]
                if col_k == col_i
                    blocks[p_ij] -= Lik * blocks[p_kj]
                    p_kj += 1
                    p_ij += 1
                elseif col_k < col_i
                    p_kj += 1
                else
                    p_ij += 1
                end
            end
        end

        # Store inv(U_{ii}) so backward substitution only performs a 5×5 matvec.
        diag_block = blocks[d_i]
        F = LinearAlgebra.lu(diag_block; check = false)
        LinearAlgebra.issuccess(F) || _throw_singular_ilu_block(i, diag_block)
        inv_diag = inv(F)
        all(isfinite, inv_diag) || _throw_singular_ilu_block(i, diag_block)
        blocks[d_i] = inv_diag
    end
    return ilu
end

"""
    LinearAlgebra.ldiv!(z::AbstractVector{T}, ilu::BlockILU0Preconditioner{T}, v::AbstractVector{T})

Solve `(L * U) z = v` in-place via block forward and backward substitution with zero heap allocations.
"""
function LinearAlgebra.ldiv!(
        z::AbstractVector{T},
        ilu::BlockILU0Preconditioner{T},
        v::AbstractVector{T}
) where {T}
    lu = ilu.lu
    n = lu.n_blocks
    row_ptr = lu.row_ptr
    col_idx = lu.col_idx
    diag_ptr = lu.diag_ptr
    blocks = lu.blocks
    y = ilu.y

    # Forward substitution: L y = v (unit block diagonal on L).
    @inbounds for i in 1:n
        yi = _block_vec_load(v, i)
        d_i = diag_ptr[i]
        for p in row_ptr[i]:(d_i - 1)
            yi -= blocks[p] * y[col_idx[p]]
        end
        y[i] = yi
    end

    # Backward substitution: U z = y using stored U_{ii}⁻¹.
    @inbounds for i in n:-1:1
        rhs = y[i]
        d_i = diag_ptr[i]
        r_end = row_ptr[i + 1] - 1
        for p in (d_i + 1):r_end
            rhs -= blocks[p] * _block_vec_load(z, col_idx[p])
        end
        _block_vec_store!(z, i, blocks[d_i] * rhs)
    end
    return z
end

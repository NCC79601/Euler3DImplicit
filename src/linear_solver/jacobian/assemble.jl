@inline function _unit_basis5(::Type{T}) where {T <: AbstractFloat}
    o = one(T)
    z = zero(T)
    return (
        SVector{5, T}(o, z, z, z, z),
        SVector{5, T}(z, o, z, z, z),
        SVector{5, T}(z, z, o, z, z),
        SVector{5, T}(z, z, z, o, z),
        SVector{5, T}(z, z, z, z, o)
    )
end

@inline function _cols_to_smat5(cols::Union{Tuple, NamedTuple})
    return hcat(cols[1], cols[2], cols[3], cols[4], cols[5])
end

@inline function _load_U(U::AbstractMatrix{T}, node::Int)::SVector{5, T} where {T}
    @inbounds return SVector{5, T}(
        U[1, node],
        U[2, node],
        U[3, node],
        U[4, node],
        U[5, node]
    )
end

@inline function _edge_flux_from_U(
        U_L::SVector{5, T},
        U_R::SVector{5, T},
        S::SVector{3, T},
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_L = conservative_to_primitive(U_L, gas)
    W_R = conservative_to_primitive(U_R, gas)
    return compute_flux(flux, W_L, W_R, S, gas)
end

"""
    assemble_jacobian_1st!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        Δτ::AbstractVector{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm=MPI.COMM_NULL;
        include_time_term::Bool=true,
        exchange_halo::Bool=true,
    ) -> BlockCSRMatrix{T}

Assemble the 0-overlap RAS 1st-order block sparse preconditioner matrix
`M = diag(V/Δτ) + ∂R₁/∂U` using edge-local and boundary-local `Enzyme` forward-mode AD.
"""
function assemble_jacobian_1st!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        Δτ::AbstractVector{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL;
        include_time_term::Bool = true,
        exchange_halo::Bool = true
) where {T}
    zero_blocks!(M)
    n_owned = disc.n_owned
    vols = disc.geom.volumes
    if include_time_term
        eye5 = SMatrix{5, 5, T, 25}(I)
        @inbounds for i in 1:n_owned
            M.blocks[M.diag_ptr[i]] = (vols[i] / Δτ[i]) * eye5
        end
    end

    exchange_halo && halo_exchange!(U, disc.halo_plan, comm)

    topo = disc.topo
    edge_normals = disc.geom.edge_normals
    flux = disc.flux
    gas = disc.gas
    basis = _unit_basis5(T)

    @inbounds for e in 1:(disc.n_active_edges)
        i = topo.edge_i[e]
        j = topo.edge_j[e]
        Ui = _load_U(U, i)
        Uj = _load_U(U, j)
        S = SVector{3, T}(edge_normals[1, e], edge_normals[2, e], edge_normals[3, e])

        if i <= n_owned
            B_L = _cols_to_smat5(
                Enzyme.autodiff(
                Forward,
                _edge_flux_from_U,
                BatchDuplicated(Ui, basis),
                Const(Uj),
                Const(S),
                Const(flux),
                Const(gas)
            )[1]
            )
            M.blocks[M.diag_ptr[i]] += B_L
            if j <= n_owned
                M.blocks[_find_block_ptr(M, j, i)] -= B_L
            end
        end

        if j <= n_owned
            B_R = _cols_to_smat5(
                Enzyme.autodiff(
                Forward,
                _edge_flux_from_U,
                Const(Ui),
                BatchDuplicated(Uj, basis),
                Const(S),
                Const(flux),
                Const(gas)
            )[1]
            )
            M.blocks[M.diag_ptr[j]] -= B_R
            if i <= n_owned
                M.blocks[_find_block_ptr(M, i, j)] += B_R
            end
        end
    end

    _assemble_bcs_jac!(M, U, disc.bcs, flux, gas, n_owned, comm)
    return M
end

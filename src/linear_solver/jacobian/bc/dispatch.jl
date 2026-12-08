"""
    _assemble_nodal_bc_jac!(M, U, pdata, bc_flux_fn, extra_args)

Assemble the diagonal `5 × 5` Enzyme forward-mode Jacobian contribution of a purely
nodal boundary flux kernel `bc_flux_fn(U_i, n, S, extra_args...)` across all owned
boundary nodes of patch `pdata`.
"""
function _assemble_nodal_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc_flux_fn::F,
        extra_args::Tuple
) where {T, F}
    basis = _unit_basis5(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        S = SVector{3, T}(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        area = norm(S)
        area <= zero(T) && continue
        n = S / area
        Ui = _load_state(U, i)
        B = _cols_to_smat5(
            Enzyme.autodiff(
            Forward,
            bc_flux_fn,
            BatchDuplicated(Ui, basis),
            Const(n),
            Const(S),
            map(Const, extra_args)...
        )[1]
        )
        M.blocks[M.diag_ptr[i]] += B
    end
    return nothing
end

function _assemble_bc_jac!(
        ::BlockCSRMatrix{T},
        ::AbstractMatrix{T},
        ::BoundaryPatchData{T},
        bc::AbstractBoundaryCondition,
        ::AbstractFlux,
        ::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    error("1st-order Jacobian assembly for $(typeof(bc)) is not implemented yet.")
end

@inline function _assemble_bcs_jac!(
        ::BlockCSRMatrix{T},
        ::AbstractMatrix{T},
        ::Tuple{},
        ::AbstractFlux,
        ::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    return nothing
end

@inline function _assemble_bcs_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        bcs::Tuple,
        flux::AbstractFlux,
        gas::GasProperties,
        n_owned::Int,
        comm::MPI.Comm
) where {T}
    pdata, bc = first(bcs)
    _assemble_bc_jac!(M, U, pdata, bc, flux, gas, n_owned, comm)
    _assemble_bcs_jac!(M, U, Base.tail(bcs), flux, gas, n_owned, comm)
    return nothing
end

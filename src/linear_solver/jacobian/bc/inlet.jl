@inline function _inlet_flux_from_U(
        U_i::SVector{5, T},
        n::SVector{3, T},
        S::SVector{3, T},
        bc::InletBC,
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    W_b = _inlet_boundary_state(W_i, n, bc, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::InletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    _assemble_nodal_bc_jac!(M, U, pdata, _inlet_flux_from_U, (bc, flux, gas))
    return nothing
end

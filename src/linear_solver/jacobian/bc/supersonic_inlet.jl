@inline function _supersonic_inlet_flux_from_U(
        U_i::SVector{5, T},
        ::SVector{3, T},
        S::SVector{3, T},
        W_b::SVector{5, T},
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::SupersonicInletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    W_b = _freestream_primitive_state(
        bc.mach, bc.pressure, bc.temperature, bc.direction, gas, T
    )
    _assemble_nodal_bc_jac!(M, U, pdata, _supersonic_inlet_flux_from_U, (W_b, flux, gas))
    return nothing
end

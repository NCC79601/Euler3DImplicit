@inline function _farfield_flux_from_U(
        U_i::SVector{5, T},
        n::SVector{3, T},
        S::SVector{3, T},
        W_inf::SVector{5, T},
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    W_b = _farfield_boundary_state(W_i, W_inf, n, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::FarfieldBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    bc.method == "riemann" ||
        error("Farfield method \"$(bc.method)\" is not implemented yet.")
    W_inf = _freestream_primitive_state(
        bc.mach,
        bc.pressure,
        bc.temperature,
        bc.direction,
        gas,
        T
    )
    _assemble_nodal_bc_jac!(M, U, pdata, _farfield_flux_from_U, (W_inf, flux, gas))
    return nothing
end

function _nondim_bc(bc::SupersonicInletBC, ref::ReferenceScales)::SupersonicInletBC
    return SupersonicInletBC(
        bc.name,
        bc.patch_names,
        bc.mach,
        bc.pressure / ref.p_ref,
        bc.temperature / ref.T_ref,
        normalize(bc.direction)
    )
end

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::SupersonicInletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    Wb = _freestream_primitive_state(
        bc.mach, bc.pressure, bc.temperature, bc.direction, gas, T)

    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        S = SVector{3, T}(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        _add_flux!(R, i, compute_flux(flux, _load_state(W, i), Wb, S, gas))
    end
    return nothing
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        ::SVector{3, T},
        bc::SupersonicInletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::T
)::T where {T}
    Wb = _freestream_primitive_state(
        bc.mach, bc.pressure, bc.temperature, bc.direction, gas, T
    )
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

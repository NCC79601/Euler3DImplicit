function _nondim_bc(bc::FarfieldBC, ref::ReferenceScales)::FarfieldBC
    if bc.method == "nrbc_1d"
        error("Farfield method \"nrbc_1d\" is not implemented yet.")
    elseif bc.method != "riemann"
        error("Farfield method \"$(bc.method)\" is not implemented yet.")
    end
    return FarfieldBC(
        bc.name,
        bc.patch_names,
        bc.mach,
        bc.pressure / ref.p_ref,
        bc.temperature / ref.T_ref,
        normalize(bc.direction),
        bc.method
    )
end

@inline function _farfield_boundary_state(
        Wi::SVector{5, T},
        W_inf::SVector{5, T},
        n::SVector{3, T},
        gas::GasProperties
)::SVector{5, T} where {T}
    ρi, ui, vi, wi, pi = Wi[1], Wi[2], Wi[3], Wi[4], Wi[5]
    ρ∞, u∞, v∞, w∞, p∞ = W_inf[1], W_inf[2], W_inf[3], W_inf[4], W_inf[5]
    ai = sqrt(gas.γ * pi / ρi)
    a∞ = sqrt(gas.γ * p∞ / ρ∞)
    qi = ui * n[1] + vi * n[2] + wi * n[3]
    q∞ = u∞ * n[1] + v∞ * n[2] + w∞ * n[3]
    Mn = qi / ai

    if Mn <= -one(T)
        return W_inf
    elseif Mn >= one(T)
        return Wi
    end

    R_plus = qi + T(2) * gas.inv_γm1 * ai
    R_minus = q∞ - T(2) * gas.inv_γm1 * a∞
    qb = T(0.5) * (R_plus + R_minus)
    ab = T(0.25) * gas.γm1 * (R_plus - R_minus)

    if qb < zero(T)
        # Subsonic inflow: entropy & tangential velocity from freestream.
        s_ref = p∞ / ρ∞^gas.γ
        ρb = (ab^2 / (gas.γ * s_ref))^gas.inv_γm1
        pb = ρb * ab^2 / gas.γ
        dq = qb - q∞
        return SVector{5, T}(ρb, u∞ + dq * n[1], v∞ + dq * n[2], w∞ + dq * n[3], pb)
    else
        # Subsonic outflow: entropy & tangential velocity from interior.
        s_ref = pi / ρi^gas.γ
        ρb = (ab^2 / (gas.γ * s_ref))^gas.inv_γm1
        pb = ρb * ab^2 / gas.γ
        dq = qb - qi
        return SVector{5, T}(ρb, ui + dq * n[1], vi + dq * n[2], wi + dq * n[3], pb)
    end
end

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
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
        Wi = _load_state(W, i)
        Wb = _farfield_boundary_state(Wi, W_inf, n, gas)
        _add_flux!(R, i, compute_flux(flux, Wi, Wb, S, gas))
    end
    return nothing
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        n::SVector{3, T},
        bc::FarfieldBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::T
)::T where {T}
    W_inf = _freestream_primitive_state(
        bc.mach, bc.pressure, bc.temperature, bc.direction, gas, T
    )
    Wb = _farfield_boundary_state(Wi, W_inf, n, gas)
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

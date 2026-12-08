function _nondim_bc(bc::InletBC, ref::ReferenceScales)::InletBC
    if !(bc.direction_method in ("normal_to_patch", "vector"))
        error("Inlet direction method \"$(bc.direction_method)\" is not implemented yet.")
    end
    dir = bc.direction_method == "vector" ? normalize(bc.direction_vector) :
          SVector{3, Float64}(0.0, 0.0, 0.0)
    return InletBC(
        bc.name,
        bc.patch_names,
        bc.total_pressure / ref.p_ref,
        bc.total_temperature / ref.T_ref,
        bc.direction_method,
        dir
    )
end

@inline function _inlet_boundary_state(
        Wi::SVector{5, T},
        n::SVector{3, T},
        bc::InletBC,
        gas::GasProperties
)::SVector{5, T} where {T}
    ρi, ui, vi, wi, pi = Wi[1], Wi[2], Wi[3], Wi[4], Wi[5]
    ai = sqrt(gas.γ * pi / ρi)
    qn_i = ui * n[1] + vi * n[2] + wi * n[3]
    # Outgoing characteristic λ = qn + a > 0 carries R+ from interior to subsonic inlet.
    R_plus = qn_i + T(2) * gas.inv_γm1 * ai

    d = bc.direction_method == "normal_to_patch" ? -n : SVector{3, T}(bc.direction_vector)
    cos_θ = max(-(d[1] * n[1] + d[2] * n[2] + d[3] * n[3]), T(1.0e-6))

    a02 = T(gas.γ * gas.R * bc.total_temperature)
    a0 = sqrt(a02)
    denom = gas.γm1 * cos_θ^2 + T(2)
    radicand = max(
        gas.γm1 * (denom * a02 - T(0.5) * gas.γm1^2 * R_plus^2),
        T(1.0e-12) * a02
    )
    ab = min((gas.γm1 * R_plus + cos_θ * sqrt(radicand)) / denom, a0)

    # Linear velocity magnitude recovery avoids sqrt(0) AD singularity at u = 0.
    ub_mag = max((T(2) * gas.inv_γm1 * ab - R_plus) / cos_θ, zero(T))
    Tratio = (ab / a0)^2
    Tb = T(bc.total_temperature) * Tratio
    pb = T(bc.total_pressure) * Tratio^(gas.γ * gas.inv_γm1)
    ρb = pb / (T(gas.R) * Tb)
    return SVector{5, T}(ρb, ub_mag * d[1], ub_mag * d[2], ub_mag * d[3], pb)
end

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::InletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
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
        Wb = _inlet_boundary_state(Wi, n, bc, gas)
        _add_flux!(R, i, compute_flux(flux, Wi, Wb, S, gas))
    end
    return nothing
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        n::SVector{3, T},
        bc::InletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::T
)::T where {T}
    Wb = _inlet_boundary_state(Wi, n, bc, gas)
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

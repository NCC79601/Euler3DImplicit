function _nondim_bc(bc::OutletBC, ref::ReferenceScales)::OutletBC
    if !(bc.pressure_mode in ("uniform", "average"))
        error("Outlet pressure_mode \"$(bc.pressure_mode)\" is not implemented yet.")
    end
    return OutletBC(
        bc.name,
        bc.patch_names,
        bc.static_pressure / ref.p_ref,
        bc.backflow_temperature / ref.T_ref,
        bc.pressure_mode,
        bc.profile_blend
    )
end

@inline function _outlet_target_pressure(
        p_i::T,
        p_mean::T,
        p_target_base::T,
        is_avg::Bool,
        profile_blend::T
)::T where {T}
    if !is_avg
        return p_target_base
    end
    p_shift = p_target_base + (one(T) - profile_blend) * (p_i - p_mean)
    return max(p_shift, T(1.0e-6) * p_target_base)
end

function _outlet_mean_pressure(
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        comm::MPI.Comm
)::T where {T}
    p_area_loc = zero(T)
    area_loc = zero(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        area = hypot(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        p_area_loc += W[5, i] * area
        area_loc += area
    end
    p_area_glob = _mpi_sum(p_area_loc, comm)
    area_glob = _mpi_sum(area_loc, comm)
    return area_glob > zero(T) ? p_area_glob / area_glob : zero(T)
end

function _outlet_mean_pressure_from_U(
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        gas::GasProperties,
        comm::MPI.Comm
)::T where {T}
    p_area_loc = zero(T)
    area_loc = zero(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        area = hypot(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        p_i = pressure(_load_state(U, i), gas)
        p_area_loc += p_i * area
        area_loc += area
    end
    p_area_glob = _mpi_sum(p_area_loc, comm)
    area_glob = _mpi_sum(area_loc, comm)
    return area_glob > zero(T) ? p_area_glob / area_glob : zero(T)
end

@inline function _outlet_boundary_state(
        Wi::SVector{5, T},
        n::SVector{3, T},
        p_target::T,
        p_backflow::T,
        T_back::T,
        gas::GasProperties
)::SVector{5, T} where {T}
    ρi, ui, vi, wi, pi = Wi[1], Wi[2], Wi[3], Wi[4], Wi[5]
    ai = sqrt(gas.γ * pi / ρi)
    qn = ui * n[1] + vi * n[2] + wi * n[3]
    Mn = qn / ai

    if Mn >= one(T)
        return Wi
    elseif Mn >= zero(T)
        dp = p_target - pi
        ρb = max(ρi + dp / ai^2, T(1.0e-8) * ρi)
        du = -dp / (ρi * ai)
        return SVector{5, T}(
            ρb,
            ui + du * n[1],
            vi + du * n[2],
            wi + du * n[3],
            p_target
        )
    else
        # Clamp backflow pressure to prevent local high-p pockets from destabilizing average mode.
        p_bf = min(p_target, p_backflow)
        ρb = p_bf / (T(gas.R) * T_back)
        return SVector{5, T}(ρb, ui, vi, wi, p_bf)
    end
end

@inline function _outlet_boundary_state(
        Wi::SVector{5, T},
        n::SVector{3, T},
        p_target::T,
        T_back::T,
        gas::GasProperties
)::SVector{5, T} where {T}
    return _outlet_boundary_state(Wi, n, p_target, p_target, T_back, gas)
end

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::OutletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        comm::MPI.Comm
) where {T}
    p_target_base = T(bc.static_pressure)
    T_back = T(bc.backflow_temperature)
    is_avg = bc.pressure_mode == "average"
    blend = T(bc.profile_blend)
    p_mean = is_avg ? _outlet_mean_pressure(W, pdata, comm) : zero(T)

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
        p_t = _outlet_target_pressure(Wi[5], p_mean, p_target_base, is_avg, blend)
        Wb = _outlet_boundary_state(Wi, n, p_t, p_target_base, T_back, gas)
        _add_flux!(R, i, compute_flux(flux, Wi, Wb, S, gas))
    end
    return nothing
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        n::SVector{3, T},
        bc::OutletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        p_mean::T
)::T where {T}
    p_base = T(bc.static_pressure)
    p_t = _outlet_target_pressure(
        Wi[5], p_mean, p_base, bc.pressure_mode == "average", T(bc.profile_blend)
    )
    Wb = _outlet_boundary_state(Wi, n, p_t, p_base, T(bc.backflow_temperature), gas)
    return compute_flux(flux, Wi, Wb, S_nd, gas)[1]
end

"""
Nondimensionalized concrete boundary-condition structs paired with `BoundaryPatchData`
in a concrete tuple for zero-dispatch evaluation inside residual kernels.
"""

struct ScaledSlipWallBC
    name::String
end

struct ScaledInletBC
    name::String
    total_pressure::Float64
    total_temperature::Float64
    direction_method::String
    direction_vector::SVector{3, Float64}
end

struct ScaledSupersonicInletBC
    name::String
    state_W::SVector{5, Float64}
end

struct ScaledOutletBC
    name::String
    static_pressure::Float64
    backflow_temperature::Float64
    pressure_mode::String
end

struct ScaledFarfieldBC
    name::String
    state_W::SVector{5, Float64}
    method::String
end

function _scale_bc(
        bc::SlipWallBC,
        ::ReferenceScales,
        ::GasProperties
)::ScaledSlipWallBC
    return ScaledSlipWallBC(bc.name)
end

function _scale_bc(bc::InletBC, ref::ReferenceScales, ::GasProperties)::ScaledInletBC
    if !(bc.direction_method in ("normal_to_patch", "vector"))
        error("Inlet direction method \"$(bc.direction_method)\" is not implemented yet.")
    end
    dir = bc.direction_method == "vector" ?
          normalize(bc.direction_vector::SVector{3, Float64}) :
          SVector{3, Float64}(0.0, 0.0, 0.0)
    return ScaledInletBC(
        bc.name,
        bc.total_pressure / ref.p_ref,
        bc.total_temperature / ref.T_ref,
        bc.direction_method,
        dir
    )
end

function _scale_bc(
        bc::SupersonicInletBC,
        ref::ReferenceScales,
        gas_nd::GasProperties
)::ScaledSupersonicInletBC
    ρ_dim = bc.pressure / (ref.R_dim * bc.temperature)
    a_dim = sqrt(gas_nd.γ * ref.R_dim * bc.temperature)
    vel_dim = (bc.mach * a_dim) * normalize(bc.direction)
    W_dim = SVector{5, Float64}(ρ_dim, vel_dim[1], vel_dim[2], vel_dim[3], bc.pressure)
    return ScaledSupersonicInletBC(bc.name, nondim_primitive(W_dim, ref))
end

function _scale_bc(bc::OutletBC, ref::ReferenceScales, ::GasProperties)::ScaledOutletBC
    if !(bc.pressure_mode in ("uniform", "average"))
        error("Outlet pressure_mode \"$(bc.pressure_mode)\" is not implemented yet.")
    end
    return ScaledOutletBC(
        bc.name,
        bc.static_pressure / ref.p_ref,
        bc.backflow_temperature / ref.T_ref,
        bc.pressure_mode
    )
end

function _scale_bc(
        bc::FarfieldBC,
        ref::ReferenceScales,
        gas_nd::GasProperties
)::ScaledFarfieldBC
    if bc.method == "nrbc_1d"
        error("Farfield method \"nrbc_1d\" is not implemented yet.")
    elseif bc.method != "riemann"
        error("Farfield method \"$(bc.method)\" is not implemented yet.")
    end
    ρ_dim = bc.pressure / (ref.R_dim * bc.temperature)
    a_dim = sqrt(gas_nd.γ * ref.R_dim * bc.temperature)
    vel_dim = (bc.mach * a_dim) * normalize(bc.direction)
    W_dim = SVector{5, Float64}(ρ_dim, vel_dim[1], vel_dim[2], vel_dim[3], bc.pressure)
    return ScaledFarfieldBC(bc.name, nondim_primitive(W_dim, ref), bc.method)
end

function _scale_bc(bc::AbstractBoundaryCondition, ::ReferenceScales, ::GasProperties)
    error("Boundary condition type $(typeof(bc)) is not implemented yet.")
end

"""
    build_boundary_conditions(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig,
        ref::ReferenceScales,
        gas_nd::GasProperties,
    ) -> Tuple

Construct concrete `(BoundaryPatchData, ScaledBC)` pairs for all configured boundary
conditions in `cfg`.
"""
function build_boundary_conditions(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig,
        ref::ReferenceScales,
        gas_nd::GasProperties
) where {T}
    opp_map = _build_boundary_face_opposite_map(dmesh.raw_mesh)
    pairs = map(cfg.physics.boundary_conditions) do bc
        pdata = _build_patch_data(
            dmesh,
            geom_nd,
            opp_map,
            bc.name,
            bc.patch_names,
            ref.L_ref
        )
        sbc = _scale_bc(bc, ref, gas_nd)
        (pdata, sbc)
    end
    return Tuple(pairs)
end

@inline function _add_flux!(R::AbstractMatrix{T}, node::Int, f::SVector{5, T}) where {T}
    @inbounds begin
        R[1, node] += f[1]
        R[2, node] += f[2]
        R[3, node] += f[3]
        R[4, node] += f[4]
        R[5, node] += f[5]
    end
    return nothing
end

@inline function _node_W(W::AbstractMatrix{T}, i::Int)::SVector{5, T} where {T}
    @inbounds return SVector{5, T}(W[1, i], W[2, i], W[3, i], W[4, i], W[5, i])
end

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        ::ScaledSlipWallBC,
        ::AbstractFlux,
        ::GasProperties,
        n_owned::Int,
        ::MPI.Comm
) where {T}
    # Blazek Galerkin face-loop interpolation: p_w = (6 p_1 + p_2 + p_3) / 8.
    c6 = T(6) / T(8)
    c1 = T(1) / T(8)
    third = one(T) / T(3)

    @inbounds for f in eachindex(pdata.face_v1)
        v1 = pdata.face_v1[f]
        v2 = pdata.face_v2[f]
        v3 = pdata.face_v3[f]
        p1 = W[5, v1]
        p2 = W[5, v2]
        p3 = W[5, v3]
        ax = third * pdata.face_areas[1, f]
        ay = third * pdata.face_areas[2, f]
        az = third * pdata.face_areas[3, f]

        if v1 <= n_owned
            pw1 = c6 * p1 + c1 * (p2 + p3)
            R[2, v1] += pw1 * ax
            R[3, v1] += pw1 * ay
            R[4, v1] += pw1 * az
        end
        if v2 <= n_owned
            pw2 = c6 * p2 + c1 * (p3 + p1)
            R[2, v2] += pw2 * ax
            R[3, v2] += pw2 * ay
            R[4, v2] += pw2 * az
        end
        if v3 <= n_owned
            pw3 = c6 * p3 + c1 * (p1 + p2)
            R[2, v3] += pw3 * ax
            R[3, v3] += pw3 * ay
            R[4, v3] += pw3 * az
        end
    end
    return nothing
end

@inline function _inlet_boundary_state(
        Wi::SVector{5, T},
        n::SVector{3, T},
        bc::ScaledInletBC,
        gas::GasProperties
)::SVector{5, T} where {T}
    ρi, ui, vi, wi, pi = Wi[1], Wi[2], Wi[3], Wi[4], Wi[5]
    ai = sqrt(gas.γ * pi / ρi)
    qn_i = ui * n[1] + vi * n[2] + wi * n[3]
    R_minus = qn_i - T(2) * gas.inv_γm1 * ai

    d = bc.direction_method == "normal_to_patch" ? -n : bc.direction_vector
    cos_θ = max(-(d[1] * n[1] + d[2] * n[2] + d[3] * n[3]), T(1.0e-6))

    a02 = T(gas.γ * gas.R * bc.total_temperature)
    a0 = sqrt(a02)
    denom = gas.γm1 * cos_θ^2 + T(2)
    radicand = max((denom * a02) / (gas.γm1 * R_minus^2) - T(0.5) * gas.γm1, T(1.0e-12))
    ab = (-R_minus * gas.γm1 / denom) * (one(T) + cos_θ * sqrt(radicand))

    # Linear velocity magnitude recovery avoids sqrt(0) AD singularity at u = 0.
    ub_mag = max((-R_minus - T(2) * gas.inv_γm1 * ab) / cos_θ, zero(T))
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
        bc::ScaledInletBC,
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
        Wi = _node_W(W, i)
        Wb = _inlet_boundary_state(Wi, n, bc, gas)
        _add_flux!(R, i, compute_flux(flux, Wi, Wb, S, gas))
    end
    return nothing
end

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::ScaledSupersonicInletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    Wb = SVector{5, T}(bc.state_W)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        S = SVector{3, T}(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        _add_flux!(R, i, compute_flux(flux, _node_W(W, i), Wb, S, gas))
    end
    return nothing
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
    if comm != MPI.COMM_NULL
        p_area_glob = MPI.Allreduce(p_area_loc, +, comm)
        area_glob = MPI.Allreduce(area_loc, +, comm)
        return area_glob > zero(T) ? p_area_glob / area_glob : zero(T)
    end
    return area_loc > zero(T) ? p_area_loc / area_loc : zero(T)
end

@inline function _outlet_boundary_state(
        Wi::SVector{5, T},
        n::SVector{3, T},
        p_target::T,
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
        ρb = p_target / (T(gas.R) * T_back)
        return SVector{5, T}(ρb, ui, vi, wi, p_target)
    end
end

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::ScaledOutletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        comm::MPI.Comm
) where {T}
    p_target_base = T(bc.static_pressure)
    T_back = T(bc.backflow_temperature)
    Δp = bc.pressure_mode == "average" ?
         p_target_base - _outlet_mean_pressure(W, pdata, comm) : zero(T)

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
        Wi = _node_W(W, i)
        p_t = bc.pressure_mode == "average" ? max(Wi[5] + Δp, T(1.0e-6) * p_target_base) :
              p_target_base
        Wb = _outlet_boundary_state(Wi, n, p_t, T_back, gas)
        _add_flux!(R, i, compute_flux(flux, Wi, Wb, S, gas))
    end
    return nothing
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
        bc::ScaledFarfieldBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    bc.method == "riemann" ||
        error("Farfield method \"$(bc.method)\" is not implemented yet.")
    W_inf = SVector{5, T}(bc.state_W)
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
        Wi = _node_W(W, i)
        Wb = _farfield_boundary_state(Wi, W_inf, n, gas)
        _add_flux!(R, i, compute_flux(flux, Wi, Wb, S, gas))
    end
    return nothing
end

@inline function _apply_bcs!(
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::Tuple{},
        ::AbstractFlux,
        ::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    return nothing
end

@inline function _apply_bcs!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        bcs::Tuple,
        flux::AbstractFlux,
        gas::GasProperties,
        n_owned::Int,
        comm::MPI.Comm
) where {T}
    pdata, bc = first(bcs)
    _apply_bc!(R, W, pdata, bc, flux, gas, n_owned, comm)
    _apply_bcs!(R, W, Base.tail(bcs), flux, gas, n_owned, comm)
    return nothing
end

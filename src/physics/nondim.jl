"""
    ReferenceScales

Reference dimensional scales used to nondimensionalize coordinates and flow states.
Selecting `u_ref = sqrt(R_dim * T_ref)` sets nondimensional `R* = 1.0`, leaving the
compressible Euler equations and ideal-gas EOS form-invariant.
"""
struct ReferenceScales
    L_ref::Float64
    ρ_ref::Float64
    u_ref::Float64
    p_ref::Float64
    T_ref::Float64
    t_ref::Float64
    R_dim::Float64
    γ::Float64
end

function ReferenceScales(L_ref::Float64, p_ref::Float64, T_ref::Float64, fluid::IdealAir)
    ρ_ref = p_ref / (fluid.R * T_ref)
    u_ref = sqrt(fluid.R * T_ref)
    t_ref = L_ref / u_ref
    return ReferenceScales(L_ref, ρ_ref, u_ref, p_ref, T_ref, t_ref, fluid.R, fluid.γ)
end

"""
    nondim_gas(ref::ReferenceScales) -> GasProperties

Return the nondimensional ideal-gas properties (`R* = 1.0`, `γ` unchanged).
"""
@inline nondim_gas(ref::ReferenceScales) = GasProperties(ref.γ, 1.0)

function _aabb_max_length(coords::AbstractMatrix{T}, comm::MPI.Comm)::Float64 where {T}
    cmin = SVector{3, Float64}(Inf, Inf, Inf)
    cmax = SVector{3, Float64}(-Inf, -Inf, -Inf)
    @inbounds for i in axes(coords, 2)
        x = SVector{3, Float64}(coords[1, i], coords[2, i], coords[3, i])
        cmin = min.(cmin, x)
        cmax = max.(cmax, x)
    end
    if comm != MPI.COMM_NULL
        gmin = Vector(cmin)
        gmax = Vector(cmax)
        MPI.Allreduce!(gmin, min, comm)
        MPI.Allreduce!(gmax, max, comm)
        return max(gmax[1] - gmin[1], gmax[2] - gmin[2], gmax[3] - gmin[3])
    end
    return maximum(cmax - cmin)
end

function _auto_reference_p_T(cfg::SimulationConfig, is_root::Bool)::Tuple{Float64, Float64}
    bcs = cfg.physics.boundary_conditions
    farfields = [bc for bc in bcs if bc isa FarfieldBC]
    if !isempty(farfields)
        if length(farfields) > 1 && is_root
            @warn "Multiple FarfieldBC entries found; using \"$(farfields[1].name)\" for auto reference_state."
        end
        return farfields[1].pressure, farfields[1].temperature
    end

    inlets = [bc for bc in bcs if bc isa InletBC]
    if !isempty(inlets)
        if length(inlets) > 1 && is_root
            @warn "Multiple InletBC entries found; using first inlet \"$(inlets[1].name)\" for auto reference_state."
        end
        return inlets[1].total_pressure, inlets[1].total_temperature
    end

    sup_inlets = [bc for bc in bcs if bc isa SupersonicInletBC]
    if !isempty(sup_inlets)
        if length(sup_inlets) > 1 && is_root
            @warn "Multiple SupersonicInletBC entries found; using \"$(sup_inlets[1].name)\" for auto reference_state."
        end
        return sup_inlets[1].pressure, sup_inlets[1].temperature
    end

    ic = cfg.physics.initial_conditions
    if ic isa UniformIC
        return ic.pressure, ic.temperature
    end
    error("Cannot infer automatic reference_state from configuration.")
end

"""
    compute_reference_scales(
        cfg::SimulationConfig,
        dmesh::DistributedMesh,
        comm::MPI.Comm=MPI.COMM_NULL,
    ) -> ReferenceScales

Compute `ReferenceScales` from `cfg` and the global domain AABB across `comm`.
"""
function compute_reference_scales(
        cfg::SimulationConfig,
        dmesh::DistributedMesh,
        comm::MPI.Comm = MPI.COMM_NULL
)::ReferenceScales
    ref_cfg = cfg.physics.reference_state
    L_ref = if ref_cfg.length !== nothing
        ref_cfg.length
    else
        _aabb_max_length(dmesh.geom.coords, comm)
    end
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    p_ref, T_ref = if ref_cfg.method == "manual"
        (ref_cfg.pressure::Float64, ref_cfg.temperature::Float64)
    else
        _auto_reference_p_T(cfg, is_root)
    end
    return ReferenceScales(L_ref, p_ref, T_ref, cfg.physics.fluid)
end

"""
    nondimensionalize_geometry(geom::DualGeometry{T}, ref::ReferenceScales) -> DualGeometry{T}

Return a copy of `geom` scaled by `L_ref`: coordinates by `1/L_ref`, volumes by
`1/L_ref^3`, and face area vectors by `1/L_ref^2`.
"""
function nondimensionalize_geometry(
        geom::DualGeometry{T},
        ref::ReferenceScales
)::DualGeometry{T} where {T}
    inv_L = one(T) / T(ref.L_ref)
    inv_L2 = inv_L^2
    inv_L3 = inv_L^3
    return DualGeometry{T}(
        geom.coords .* inv_L,
        geom.volumes .* inv_L3,
        geom.edge_normals .* inv_L2,
        [pn .* inv_L2 for pn in geom.patch_normals]
    )
end

@inline function nondim_primitive(W_dim::SVector{5, T}, ref::ReferenceScales) where {T}
    inv_ρ = one(T) / T(ref.ρ_ref)
    inv_u = one(T) / T(ref.u_ref)
    inv_p = one(T) / T(ref.p_ref)
    return SVector{5, T}(
        W_dim[1] * inv_ρ,
        W_dim[2] * inv_u,
        W_dim[3] * inv_u,
        W_dim[4] * inv_u,
        W_dim[5] * inv_p
    )
end

@inline function redim_primitive(W_nd::SVector{5, T}, ref::ReferenceScales) where {T}
    return SVector{5, T}(
        W_nd[1] * T(ref.ρ_ref),
        W_nd[2] * T(ref.u_ref),
        W_nd[3] * T(ref.u_ref),
        W_nd[4] * T(ref.u_ref),
        W_nd[5] * T(ref.p_ref)
    )
end

@inline function nondim_conservative(U_dim::SVector{5, T}, ref::ReferenceScales) where {T}
    inv_ρ = one(T) / T(ref.ρ_ref)
    inv_m = one(T) / T(ref.ρ_ref * ref.u_ref)
    inv_p = one(T) / T(ref.p_ref)
    return SVector{5, T}(
        U_dim[1] * inv_ρ,
        U_dim[2] * inv_m,
        U_dim[3] * inv_m,
        U_dim[4] * inv_m,
        U_dim[5] * inv_p
    )
end

@inline function redim_conservative(U_nd::SVector{5, T}, ref::ReferenceScales) where {T}
    m_ref = T(ref.ρ_ref * ref.u_ref)
    return SVector{5, T}(
        U_nd[1] * T(ref.ρ_ref),
        U_nd[2] * m_ref,
        U_nd[3] * m_ref,
        U_nd[4] * m_ref,
        U_nd[5] * T(ref.p_ref)
    )
end

function _initialize_flow!(
        ::AbstractMatrix{Float64},
        ic::AbstractInitialCondition,
        ::ReferenceScales,
        ::GasProperties
)
    error("Initial condition type $(typeof(ic)) is not implemented yet.")
end

function _initialize_flow!(
        U::AbstractMatrix{Float64},
        ic::UniformIC,
        ref::ReferenceScales,
        gas_nd::GasProperties
)
    ρ_dim = ic.pressure / (ref.R_dim * ic.temperature)
    W_dim = SVector{5, Float64}(
        ρ_dim,
        ic.velocity[1],
        ic.velocity[2],
        ic.velocity[3],
        ic.pressure
    )
    W_nd = nondim_primitive(W_dim, ref)
    U_nd = primitive_to_conservative(W_nd, gas_nd)
    @inbounds for i in axes(U, 2)
        U[1, i] = U_nd[1]
        U[2, i] = U_nd[2]
        U[3, i] = U_nd[3]
        U[4, i] = U_nd[4]
        U[5, i] = U_nd[5]
    end
    return U
end

function _initialize_flow!(
        U::AbstractMatrix{Float64},
        cfg::SimulationConfig,
        ref::ReferenceScales,
        gas_nd::GasProperties
)
    return _initialize_flow!(U, cfg.physics.initial_conditions, ref, gas_nd)
end

@inline function _derived_thermodynamics(W_dim::SVector{5, Float64}, ref::ReferenceScales)
    ρ, u, v, w, p = W_dim[1], W_dim[2], W_dim[3], W_dim[4], W_dim[5]
    Temp = p / (ρ * ref.R_dim)
    γ = ref.γ
    γm1 = γ - 1.0
    a_snd = sqrt(γ * ref.R_dim * Temp)
    mach = hypot(u, v, w) / a_snd
    isen = 1.0 + 0.5 * γm1 * mach^2
    p0 = p * isen^(γ / γm1)
    T0 = Temp * isen
    return (
        ρ = ρ, u = u, v = v, w = w, p = p, T = Temp, a = a_snd, M = mach, p0 = p0, T0 = T0)
end

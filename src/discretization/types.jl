"""
    ResidualWorkspace{T<:AbstractFloat}

Preallocated scratch buffers for zero-allocation residual and AD JVP evaluations.
- `W` (`5 × n_local`): primitive variables `(ρ, u, v, w, p)ᵀ`
- `∇W` (`3 × 5 × n_local`): primitive gradients (reshaped to `15 × n_local` for halo exchange)
- `W_min`, `W_max`, `Ψ` (`5 × n_local`): 1-ring extrema and nodal slope limiters
"""
struct ResidualWorkspace{T <: AbstractFloat}
    W::Matrix{T}
    ∇W::Array{T, 3}
    W_min::Matrix{T}
    W_max::Matrix{T}
    Ψ::Matrix{T}
end

function ResidualWorkspace{T}(n_local::Int) where {T <: AbstractFloat}
    return ResidualWorkspace{T}(
        zeros(T, 5, n_local),
        zeros(T, 3, 5, n_local),
        zeros(T, 5, n_local),
        zeros(T, 5, n_local),
        ones(T, 5, n_local)
    )
end

ResidualWorkspace(dmesh::DistributedMesh{T}) where {T} = ResidualWorkspace{T}(dmesh.n_local)

@inline function _zero_workspace!(ws::ResidualWorkspace{T}) where {T}
    fill!(ws.W, zero(T))
    fill!(ws.∇W, zero(T))
    fill!(ws.W_min, zero(T))
    fill!(ws.W_max, zero(T))
    fill!(ws.Ψ, zero(T))
    return nothing
end

"""
    SpatialDiscretization{T, FL, L, BCs}

Complete concrete container holding nondimensional geometry, topology, reference scales,
WLSQ gradient operators, flux, limiter, and boundary conditions.
"""
struct SpatialDiscretization{
    T <: AbstractFloat,
    FL <: AbstractFlux,
    L <: AbstractLimiter,
    BCs <: Tuple
}
    n_owned::Int
    n_local::Int
    n_active_edges::Int
    accuracy_order::Int
    ref::ReferenceScales
    gas::GasProperties
    topo::DualTopology
    geom::DualGeometry{T}
    proj_areas::Matrix{T}
    halo_plan::HaloPlan
    wlsq::WLSQOperators{T}
    flux::FL
    limiter::L
    bcs::BCs
end

function Base.show(io::IO, disc::SpatialDiscretization{T}) where {T}
    print(
        io,
        "SpatialDiscretization{",
        T,
        "}(owned=",
        disc.n_owned,
        ", local=",
        disc.n_local,
        ", active_edges=",
        disc.n_active_edges,
        ", order=",
        disc.accuracy_order,
        ", flux=",
        config_name(typeof(disc.flux)),
        ", limiter=",
        config_name(typeof(disc.limiter)),
        ", bcs=",
        length(disc.bcs),
        ")"
    )
end

function _compute_projected_areas(
        topo::DualTopology,
        geom::DualGeometry{T},
        n_owned::Int,
        n_active_edges::Int
)::Matrix{T} where {T}
    proj = zeros(T, 3, n_owned)
    half = T(0.5)
    @inbounds for e in 1:n_active_edges
        i = topo.edge_i[e]
        j = topo.edge_j[e]
        ax = half * abs(geom.edge_normals[1, e])
        ay = half * abs(geom.edge_normals[2, e])
        az = half * abs(geom.edge_normals[3, e])
        if i <= n_owned
            proj[1, i] += ax
            proj[2, i] += ay
            proj[3, i] += az
        end
        if j <= n_owned
            proj[1, j] += ax
            proj[2, j] += ay
            proj[3, j] += az
        end
    end
    @inbounds for pid in eachindex(topo.patch_nodes)
        pnodes = topo.patch_nodes[pid]
        pnorm = geom.patch_normals[pid]
        for (k, v) in enumerate(pnodes)
            v <= n_owned || continue
            proj[1, v] += half * abs(pnorm[1, k])
            proj[2, v] += half * abs(pnorm[2, k])
            proj[3, v] += half * abs(pnorm[3, k])
        end
    end
    return proj
end

"""
    build_spatial_discretization(
        dmesh::DistributedMesh{T},
        cfg::SimulationConfig,
        comm::MPI.Comm=MPI.COMM_NULL,
    ) -> SpatialDiscretization

Construct `SpatialDiscretization` from distributed mesh `dmesh` and top-level `cfg`.
"""
function build_spatial_discretization(
        dmesh::DistributedMesh{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL
) where {T <: AbstractFloat}
    cfg.physics.equation isa EulerEquation ||
        error("Equation model $(typeof(cfg.physics.equation)) is not implemented yet.")

    ref = compute_reference_scales(cfg, dmesh, comm)
    gas_nd = nondim_gas(ref)
    geom_nd = nondimensionalize_geometry(dmesh.geom, ref)
    proj_areas = _compute_projected_areas(
        dmesh.topo,
        geom_nd,
        dmesh.n_owned,
        dmesh.n_active_edges
    )
    wlsq = build_wlsq_operators(dmesh, geom_nd, cfg)
    bcs = build_boundary_conditions(dmesh, geom_nd, cfg, ref)

    return SpatialDiscretization(
        dmesh.n_owned,
        dmesh.n_local,
        dmesh.n_active_edges,
        cfg.physics.accuracy_order,
        ref,
        gas_nd,
        dmesh.topo,
        geom_nd,
        proj_areas,
        dmesh.halo_plan,
        wlsq,
        cfg.physics.flux,
        cfg.physics.limiter,
        bcs
    )
end

"""
    initialize_flow!(
        U::AbstractMatrix{Float64},
        cfg::SimulationConfig,
        disc::SpatialDiscretization,
    )

Populate nondimensional conservative state matrix `U` (`5 × n_local`) from the initial
condition configured in `cfg`.
"""
function initialize_flow!(
        U::AbstractMatrix{Float64},
        cfg::SimulationConfig,
        disc::SpatialDiscretization
)
    return _initialize_flow!(U, cfg, disc.ref, disc.gas)
end

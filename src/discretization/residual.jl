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

@inline function _sub_flux!(R::AbstractMatrix{T}, node::Int, f::SVector{5, T}) where {T}
    @inbounds begin
        R[1, node] -= f[1]
        R[2, node] -= f[2]
        R[3, node] -= f[3]
        R[4, node] -= f[4]
        R[5, node] -= f[5]
    end
    return nothing
end

@inline function _reconstruct_state(
        W::AbstractMatrix{T},
        ∇W::Array{T, 3},
        Ψ::AbstractMatrix{T},
        node::Int,
        dx::T,
        dy::T,
        dz::T
)::SVector{5, T} where {T}
    @inbounds begin
        w1 = W[1, node] +
             Ψ[1, node] * (∇W[1, 1, node] * dx + ∇W[2, 1, node] * dy + ∇W[3, 1, node] * dz)
        w2 = W[2, node] +
             Ψ[2, node] * (∇W[1, 2, node] * dx + ∇W[2, 2, node] * dy + ∇W[3, 2, node] * dz)
        w3 = W[3, node] +
             Ψ[3, node] * (∇W[1, 3, node] * dx + ∇W[2, 3, node] * dy + ∇W[3, 3, node] * dz)
        w4 = W[4, node] +
             Ψ[4, node] * (∇W[1, 4, node] * dx + ∇W[2, 4, node] * dy + ∇W[3, 4, node] * dz)
        w5 = W[5, node] +
             Ψ[5, node] * (∇W[1, 5, node] * dx + ∇W[2, 5, node] * dy + ∇W[3, 5, node] * dz)
        # Guard against unphysical negative reconstructed density/pressure by falling back to 1st order.
        if w1 <= zero(T) || w5 <= zero(T)
            return SVector{5, T}(W[1, node], W[2, node], W[3, node], W[4, node], W[5, node])
        end
        return SVector{5, T}(w1, w2, w3, w4, w5)
    end
end

function _accumulate_edges_1st!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        topo::DualTopology,
        edge_normals::AbstractMatrix{T},
        n_owned::Int,
        n_active_edges::Int,
        flux::AbstractFlux,
        gas::GasProperties
) where {T}
    @inbounds for e in 1:n_active_edges
        i = topo.edge_i[e]
        j = topo.edge_j[e]
        S = SVector{3, T}(edge_normals[1, e], edge_normals[2, e], edge_normals[3, e])
        f = compute_flux(flux, _load_state(W, i), _load_state(W, j), S, gas)
        i <= n_owned && _add_flux!(R, i, f)
        j <= n_owned && _sub_flux!(R, j, f)
    end
    return nothing
end

function _accumulate_edges_1st!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        disc::SpatialDiscretization{T}
) where {T}
    return _accumulate_edges_1st!(
        R, W, disc.topo, disc.geom.edge_normals,
        disc.n_owned, disc.n_active_edges, disc.flux, disc.gas
    )
end

function _accumulate_edges_2nd!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        ∇W::Array{T, 3},
        Ψ::AbstractMatrix{T},
        topo::DualTopology,
        coords::AbstractMatrix{T},
        edge_normals::AbstractMatrix{T},
        n_owned::Int,
        n_active_edges::Int,
        flux::AbstractFlux,
        gas::GasProperties
) where {T}
    half = T(0.5)
    @inbounds for e in 1:n_active_edges
        i = topo.edge_i[e]
        j = topo.edge_j[e]
        dx = half * (coords[1, j] - coords[1, i])
        dy = half * (coords[2, j] - coords[2, i])
        dz = half * (coords[3, j] - coords[3, i])

        WL = _reconstruct_state(W, ∇W, Ψ, i, dx, dy, dz)
        WR = _reconstruct_state(W, ∇W, Ψ, j, -dx, -dy, -dz)
        S = SVector{3, T}(edge_normals[1, e], edge_normals[2, e], edge_normals[3, e])

        f = compute_flux(flux, WL, WR, S, gas)
        i <= n_owned && _add_flux!(R, i, f)
        j <= n_owned && _sub_flux!(R, j, f)
    end
    return nothing
end

function _accumulate_edges_2nd!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        ∇W::Array{T, 3},
        Ψ::AbstractMatrix{T},
        disc::SpatialDiscretization{T}
) where {T}
    return _accumulate_edges_2nd!(
        R, W, ∇W, Ψ, disc.topo, disc.geom.coords, disc.geom.edge_normals,
        disc.n_owned, disc.n_active_edges, disc.flux, disc.gas
    )
end

"""
    compute_residual_1st!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm=MPI.COMM_NULL;
        exchange_halo::Bool=true,
    )

Evaluate the 1st-order spatial residual `R` (`5 × n_owned` or `5 × n_local`, only owned
columns `1:disc.n_owned` are populated) satisfying `V_i dU_i/dt + R_i(U) = 0`.
"""
function compute_residual_1st!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm = MPI.COMM_NULL;
        exchange_halo::Bool = true
) where {T}
    fill!(R, zero(T))
    exchange_halo && halo_exchange!(U, disc.halo_plan, comm)
    conservative_to_primitive!(ws.W, U, disc.gas)
    _accumulate_edges_1st!(R, ws.W, disc)
    _apply_bcs!(R, ws.W, disc.bcs, disc.flux, disc.gas, disc.n_owned, comm)
    return R
end

"""
    compute_residual_2nd!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm=MPI.COMM_NULL;
        exchange_halo::Bool=true,
    )

Evaluate the 2nd-order spatial residual `R` using WLSQ primitive gradients, slope limiting,
two-pass halo communication (`U` and `(∇W, Ψ)`), HLLC fluxes, and weak boundary conditions.
"""
function compute_residual_2nd!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm = MPI.COMM_NULL;
        exchange_halo::Bool = true,
        freeze_limiter::Bool = false
) where {T}
    fill!(R, zero(T))
    exchange_halo && halo_exchange!(U, disc.halo_plan, comm)
    conservative_to_primitive!(ws.W, U, disc.gas)

    compute_gradients!(ws.∇W, ws.W, disc.wlsq)
    if !freeze_limiter
        compute_limiters!(
            ws.Ψ,
            ws.W_min,
            ws.W_max,
            ws.W,
            ws.∇W,
            disc.wlsq,
            disc.geom,
            disc.limiter
        )
    end
    if exchange_halo
        halo_exchange!(reshape(ws.∇W, 15, disc.n_local), disc.halo_plan, comm)
        !freeze_limiter && halo_exchange!(ws.Ψ, disc.halo_plan, comm)
    end

    _accumulate_edges_2nd!(R, ws.W, ws.∇W, ws.Ψ, disc)
    _apply_bcs!(R, ws.W, disc.bcs, disc.flux, disc.gas, disc.n_owned, comm)
    return R
end

"""
    compute_residual!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm=MPI.COMM_NULL;
        exchange_halo::Bool=true,
        freeze_limiter::Bool=false,
        order::Int=disc.accuracy_order,
    )

Dispatch to 1st-order or 2nd-order residual assembly according to `order` (defaults to
`disc.accuracy_order`).
"""
function compute_residual!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm = MPI.COMM_NULL;
        exchange_halo::Bool = true,
        freeze_limiter::Bool = false,
        order::Int = disc.accuracy_order
) where {T}
    if order == 1
        return compute_residual_1st!(R, U, disc, ws, comm; exchange_halo = exchange_halo)
    elseif order == 2
        return compute_residual_2nd!(
            R, U, disc, ws, comm; exchange_halo = exchange_halo,
            freeze_limiter = freeze_limiter
        )
    end
    error("Unsupported accuracy_order $(order).")
end

function _residual_kernel!(
        R::AbstractMatrix{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm,
        order::Int,
        exchange_halo::Bool,
        freeze_limiter::Bool
) where {T}
    if order == 1
        compute_residual_1st!(R, U, disc, ws, comm; exchange_halo = exchange_halo)
    else
        compute_residual_2nd!(
            R, U, disc, ws, comm; exchange_halo = exchange_halo,
            freeze_limiter = freeze_limiter
        )
    end
    return nothing
end

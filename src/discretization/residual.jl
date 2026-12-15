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

"""
    _residual_kernel!(R, U, disc, ws, comm, order, exchange_halo, freeze_limiter) -> Nothing

Positional-only, `nothing`-returning residual entry point used at `Enzyme.autodiff`
boundaries (avoiding keyword-argument wrappers and aliased return-value activity).
"""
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

@inline function _eval_mon_tuple!(
        ::AbstractVector{T},
        ::Tuple{},
        ::Int,
        ::AbstractMatrix{T},
        ::SpatialDiscretization{T},
        ::MPI.Comm
) where {T}
    return nothing
end

@inline function _eval_mon_tuple!(
        topo_vals::AbstractVector{T},
        mons::Tuple,
        k::Int,
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
) where {T}
    rmon = first(mons)
    topo_vals[k] = rmon isa ResolvedCompositeMonitor ?
                   _evaluate_composite(rmon, topo_vals) :
                   evaluate_monitor(rmon, U, disc, comm)
    _eval_mon_tuple!(topo_vals, Base.tail(mons), k + 1, U, disc, comm)
    return nothing
end

function _evaluate_objective_root(
        mons_tuple::Tuple,
        obj_topo_idx::Int,
        topo_vals::AbstractVector{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
)::T where {T}
    _eval_mon_tuple!(topo_vals, mons_tuple, 1, U, disc, comm)
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    return is_root ? topo_vals[obj_topo_idx] : zero(T)
end

function _compute_objective_dU!(
        dU::Matrix{T},
        mons_tuple::Tuple,
        obj_topo_idx::Int,
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
)::T where {T}
    n_mons = length(mons_tuple)
    topo_vals = zeros(T, n_mons)
    dtopo_vals = zeros(T, n_mons)
    fill!(dU, zero(T))
    Enzyme.autodiff(
        Reverse,
        _evaluate_objective_root,
        Active,
        Const(mons_tuple),
        Const(obj_topo_idx),
        Duplicated(topo_vals, dtopo_vals),
        Duplicated(U, dU),
        Const(disc),
        Const(comm)
    )
    halo_exchange!(U, disc.halo_plan, comm)
    halo_accumulate!(dU, disc.halo_plan, comm)
    return topo_vals[obj_topo_idx]
end

@inline function _eval_mon_tuple_active!(
        ::AbstractVector{T},
        ::Tuple{},
        ::Int,
        ::AbstractVector{Int},
        ::AbstractVector{Int},
        ::DualGeometry{T},
        ::AbstractVector{BoundaryPatchData{T}},
        ::AbstractVector{BoundaryPatchData{T}},
        ::AbstractVector{Float64},
        ::Vector{Int},
        ::AbstractMatrix{T},
        ::SpatialDiscretization{T},
        ::MPI.Comm
) where {T}
    return nothing
end

@inline function _eval_mon_tuple_active!(
        topo_vals::AbstractVector{T},
        mons::Tuple,
        k::Int,
        mon_map_idx::AbstractVector{Int},
        bc_match_idx::AbstractVector{Int},
        geom_nd::DualGeometry{T},
        bc_pdatas::AbstractVector{BoundaryPatchData{T}},
        mon_pdatas::AbstractVector{BoundaryPatchData{T}},
        α_bc::AbstractVector{Float64},
        bc_offsets::Vector{Int},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
) where {T}
    rmon = first(mons)
    val = if rmon isa ResolvedCompositeMonitor
        _evaluate_composite(rmon, topo_vals)
    elseif rmon isa ResolvedVolumeMonitor
        _evaluate_volume_monitor(rmon, geom_nd.volumes, U, disc, comm)
    else
        mpdata = mon_pdatas[mon_map_idx[k]]
        mtype = rmon.cfg.monitor_type
        if mtype == "force"
            _evaluate_surface_force(mpdata, rmon.cfg.direction, U, disc, comm)
        elseif mtype in ("mass_flow", "mass_flow_average")
            bi = bc_match_idx[k]
            if bi > 0
                _eval_surface_mass_flow_at_bc(
                    mtype, rmon.field, mpdata, disc.bcs, bc_pdatas, 1, bi,
                    α_bc, bc_offsets, U, disc, comm
                )
            else
                _evaluate_surface_mass_flow(
                    mtype, rmon.field, mpdata, nothing, nothing, U, disc, comm
                )
            end
        else
            _evaluate_surface_field_stats(
                mtype, rmon.field, mpdata, U, disc, T(rmon.cfg.ks_rho), comm
            )
        end
    end
    topo_vals[k] = val
    _eval_mon_tuple_active!(
        topo_vals, Base.tail(mons), k + 1, mon_map_idx, bc_match_idx, geom_nd,
        bc_pdatas, mon_pdatas, α_bc, bc_offsets, U, disc, comm
    )
    return nothing
end

function _compute_residual_active!(
        R_buf::Matrix{T},
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        geom_nd::DualGeometry{T},
        bc_pdatas::Vector{BoundaryPatchData{T}},
        wlsq_coeffs::Matrix{T},
        α_bc::Vector{Float64},
        ws::ResidualWorkspace{T},
        comm::MPI.Comm,
        freeze_limiter::Bool = false
) where {T}
    fill!(R_buf, zero(T))
    halo_exchange!(U, disc.halo_plan, comm)
    conservative_to_primitive!(ws.W, U, disc.gas)
    if disc.accuracy_order == 1
        _accumulate_edges_1st!(
            R_buf, ws.W, disc.topo, geom_nd.edge_normals,
            disc.n_owned, disc.n_active_edges, disc.flux, disc.gas
        )
    else
        wlsq_curr = WLSQOperators{T}(
            disc.wlsq.n_owned, disc.wlsq.offsets, disc.wlsq.neighbors, wlsq_coeffs
        )
        compute_gradients!(ws.∇W, ws.W, wlsq_curr)
        if !freeze_limiter
            compute_limiters!(
                ws.Ψ, ws.W_min, ws.W_max, ws.W, ws.∇W, wlsq_curr, geom_nd, disc.limiter
            )
        end
        halo_exchange!(reshape(ws.∇W, 15, disc.n_local), disc.halo_plan, comm)
        !freeze_limiter && halo_exchange!(ws.Ψ, disc.halo_plan, comm)
        _accumulate_edges_2nd!(
            R_buf, ws.W, ws.∇W, ws.Ψ, disc.topo, geom_nd.coords, geom_nd.edge_normals,
            disc.n_owned, disc.n_active_edges, disc.flux, disc.gas
        )
    end
    _apply_bcs_active!(
        R_buf, ws.W, disc.bcs, bc_pdatas, 1, α_bc, 1,
        disc.ref, disc.flux, disc.gas, disc.n_owned, comm
    )
    return nothing
end

"""
    _evaluate_active_residual_and_objective!(
        coords_dim::Matrix{T},
        α_bc::Vector{T},
        act::AdjointActiveBuffers{T},
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ctx::AdjointDerivativeContext,
        comm::MPI.Comm,
        freeze_limiter::Bool = false,
    ) -> T

Shared AD-active evaluation of geometry/WLSQ, spatial residual `act.R_buf`, and scalar
objective `J` (returned on rank 0) for both Reverse total derivative and Forward-AD tests.
When `freeze_limiter == true`, holds `act.ws.Ψ` fixed at the converged primal limiter state.
"""
function _evaluate_active_residual_and_objective!(
        coords_dim::Matrix{T},
        α_bc::Vector{T},
        act::AdjointActiveBuffers{T},
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ctx::AdjointDerivativeContext,
        comm::MPI.Comm,
        freeze_limiter::Bool = false
)::T where {T}
    recompute_geometry_and_wlsq!(
        act.geom_nd,
        act.bc_pdatas,
        act.mon_pdatas,
        act.wlsq_coeffs,
        coords_dim,
        ctx.diff_topo,
        disc.wlsq,
        ctx.grad_cfg,
        disc.ref,
        act.q_buf,
        act.w_buf
    )
    _compute_residual_active!(
        act.R_buf, U, disc, act.geom_nd, act.bc_pdatas, act.wlsq_coeffs, α_bc, act.ws, comm,
        freeze_limiter
    )
    _eval_mon_tuple_active!(
        act.topo_vals, ctx.mons_tuple, 1, ctx.mon_map_idx, ctx.bc_match_idx, act.geom_nd,
        act.bc_pdatas, act.mon_pdatas, α_bc, ctx.bc_offsets, U, disc, comm
    )
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    return is_root ? act.topo_vals[ctx.obj_topo_idx] : zero(T)
end

# Adjoint Lagrangian: L(x, α_bc) = J(U, x, α_bc) - ψᵀ R(U, x, α_bc).
# Holding U and ψ fixed, reverse-mode AD directly yields total derivatives
# dJ/dx = ∂L/∂x and dJ/dα_bc = ∂L/∂α_bc.
function _evaluate_lagrangian(
        coords_dim::Matrix{T},
        α_bc::Vector{T},
        act::AdjointActiveBuffers{T},
        U::Matrix{T},
        ψ::Matrix{T},
        disc::SpatialDiscretization{T},
        ctx::AdjointDerivativeContext,
        comm::MPI.Comm,
        freeze_limiter::Bool = false
)::T where {T}
    J_val = _evaluate_active_residual_and_objective!(
        coords_dim, α_bc, act, U, disc, ctx, comm, freeze_limiter
    )
    inner = zero(T)
    R_buf = act.R_buf
    @inbounds for i in 1:(disc.n_owned), q in 1:5

        inner += ψ[q, i] * R_buf[q, i]
    end
    return J_val - inner
end

function _build_adjoint_diff_workspace(
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        mons_sub::Vector{Any},
        obj_topo_idx::Int,
        cfg::SimulationConfig
)::AdjointDiffWorkspace{T} where {T}
    diff_topo = build_geometry_diff_topology(dmesh, disc, cfg, mons_sub)
    geom_work = DualGeometry{T}(
        copy(disc.geom.coords),
        copy(disc.geom.volumes),
        copy(disc.geom.edge_normals),
        [copy(pn) for pn in disc.geom.patch_normals]
    )
    bc_pdatas = BoundaryPatchData{T}[BoundaryPatchData{T}(
                                         pair[1].name, pair[1].owned_nodes,
                                         copy(pair[1].owned_normals),
                                         pair[1].face_v1, pair[1].face_v2, pair[1].face_v3,
                                         copy(pair[1].face_areas)
                                     )
                                     for pair in disc.bcs]
    mon_pdatas = BoundaryPatchData{T}[]
    mon_map_idx = zeros(Int, length(mons_sub))
    bc_match_idx = zeros(Int, length(mons_sub))
    for (k, rmon) in enumerate(mons_sub)
        if rmon isa ResolvedSurfaceMonitor
            pd = rmon.pdata
            push!(
                mon_pdatas,
                BoundaryPatchData{T}(
                    pd.name, pd.owned_nodes, copy(pd.owned_normals),
                    pd.face_v1, pd.face_v2, pd.face_v3, copy(pd.face_areas)
                )
            )
            mon_map_idx[k] = length(mon_pdatas)
            if rmon.bc_pdata !== nothing
                for (bi, pair) in enumerate(disc.bcs)
                    if pair[1] === rmon.bc_pdata
                        bc_match_idx[k] = bi
                        break
                    end
                end
            end
        end
    end

    max_deg = max(1, diff_topo.max_deg)
    act = AdjointActiveBuffers{T}(
        geom_work,
        bc_pdatas,
        mon_pdatas,
        copy(disc.wlsq.coeffs),
        zeros(T, 3, max_deg),
        zeros(T, max_deg),
        ResidualWorkspace(dmesh),
        zeros(T, 5, disc.n_owned),
        zeros(T, length(mons_sub))
    )
    dact = _clone_zero_active_buffers(act)
    mons_tuple = Tuple(mons_sub)
    ctx = AdjointDerivativeContext{typeof(mons_tuple)}(
        diff_topo,
        mons_tuple,
        mon_map_idx,
        bc_match_idx,
        bc_param_offsets(disc.bcs),
        obj_topo_idx,
        cfg.physics.gradient
    )
    return AdjointDiffWorkspace{T, typeof(mons_tuple)}(act, dact, ctx)
end

function _compute_total_derivatives!(
        dX::Matrix{Float64},
        dα_bc::Vector{Float64},
        ψ::Matrix{Float64},
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        diff_ws::AdjointDiffWorkspace{Float64},
        bc_pack::BCParamPack,
        comm::MPI.Comm;
        ws::Union{Nothing, ResidualWorkspace{Float64}} = nothing,
        freeze_limiter::Bool = false
)
    coords_dim = copy(dmesh.raw_mesh.coords)
    α_bc = copy(bc_pack.values_dim)
    fill!(dX, 0.0)
    fill!(dα_bc, 0.0)
    if freeze_limiter && ws !== nothing
        copyto!(diff_ws.act.ws.Ψ, ws.Ψ)
        halo_exchange!(diff_ws.act.ws.Ψ, disc.halo_plan, comm)
    end
    _zero_active_buffers!(diff_ws.dact)

    Enzyme.autodiff(
        Reverse,
        _evaluate_lagrangian,
        Active,
        Duplicated(coords_dim, dX),
        Duplicated(α_bc, dα_bc),
        Duplicated(diff_ws.act, diff_ws.dact),
        Const(U),
        Const(ψ),
        Const(disc),
        Const(diff_ws.ctx),
        Const(comm),
        Const(freeze_limiter)
    )

    halo_accumulate!(dX, disc.halo_plan, comm)
    if comm != MPI.COMM_NULL && !isempty(dα_bc)
        MPI.Allreduce!(dα_bc, +, comm)
    end
    return nothing
end

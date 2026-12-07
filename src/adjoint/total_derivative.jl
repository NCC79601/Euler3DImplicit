"""
    AdjointObjectiveResult

Solved discrete adjoint state and total sensitivity result for a single objective monitor
using the implicit-function formulation `(∂R/∂U)ᵀ ψ = (∂J/∂U)ᵀ` and
`dJ/dx = ∂J/∂x - ψᵀ ∂R/∂x`.
"""
struct AdjointObjectiveResult
    name::String
    value::Float64
    converged::Bool
    n_iters::Int
    rel_residual::Float64
    wall_time_s::Float64
    ψ::Matrix{Float64}
    dJ_dX::Matrix{Float64}
    bc_sensitivities::Vector{Tuple{String, Float64, String}}
end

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
        comm::MPI.Comm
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
        compute_limiters!(
            ws.Ψ, ws.W_min, ws.W_max, ws.W, ws.∇W, wlsq_curr, geom_nd, disc.limiter
        )
        halo_exchange!(reshape(ws.∇W, 15, disc.n_local), disc.halo_plan, comm)
        halo_exchange!(ws.Ψ, disc.halo_plan, comm)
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

# Implicit-function sensitivity functional: J(U, X, α_bc) - ψᵀ R(U, X, α_bc), whose
# reverse-AD derivative at fixed U yields dJ/dx = ∂J/∂x - ψᵀ ∂R/∂x.
function _total_derivative_eval(
        coords_dim::Matrix{T},
        α_bc::Vector{T},
        geom_nd::DualGeometry{T},
        bc_pdatas::Vector{BoundaryPatchData{T}},
        mon_pdatas::Vector{BoundaryPatchData{T}},
        wlsq_coeffs::Matrix{T},
        q_buf::Matrix{T},
        w_buf::Vector{T},
        ws::ResidualWorkspace{T},
        R_buf::Matrix{T},
        topo_vals::Vector{T},
        U::Matrix{T},
        ψ::Matrix{T},
        disc::SpatialDiscretization{T},
        mons_tuple::Tuple,
        mon_map_idx::Vector{Int},
        bc_match_idx::Vector{Int},
        bc_offsets::Vector{Int},
        obj_topo_idx::Int,
        diff_topo::GeometryDiffTopology,
        grad_cfg::WLSQGradientConfig,
        comm::MPI.Comm
)::T where {T}
    recompute_geometry_and_wlsq!(
        geom_nd,
        bc_pdatas,
        mon_pdatas,
        wlsq_coeffs,
        coords_dim,
        diff_topo,
        disc.wlsq,
        grad_cfg,
        disc.ref,
        q_buf,
        w_buf
    )
    _compute_residual_active!(
        R_buf, U, disc, geom_nd, bc_pdatas, wlsq_coeffs, α_bc, ws, comm
    )
    _eval_mon_tuple_active!(
        topo_vals, mons_tuple, 1, mon_map_idx, bc_match_idx, geom_nd,
        bc_pdatas, mon_pdatas, α_bc, bc_offsets, U, disc, comm
    )
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    J_val = is_root ? topo_vals[obj_topo_idx] : zero(T)

    inner = zero(T)
    @inbounds for i in 1:(disc.n_owned), q in 1:5

        inner += ψ[q, i] * R_buf[q, i]
    end
    return J_val - inner
end

function _prepare_adjoint_diff_buffers(
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        mons_sub::Vector{Any},
        cfg::SimulationConfig
) where {T}
    diff_topo = build_geometry_diff_topology(dmesh, disc, cfg, mons_sub)
    geom_work = DualGeometry{T}(
        copy(disc.geom.coords),
        copy(disc.geom.volumes),
        copy(disc.geom.edge_normals),
        [copy(pn) for pn in disc.geom.patch_normals]
    )
    bc_pdatas = BoundaryPatchData{T}[BoundaryPatchData{T}(
                                         pair[1].name, pair[1].owned_nodes, copy(pair[1].owned_normals),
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
    wlsq_coeffs = copy(disc.wlsq.coeffs)
    q_buf = zeros(T, 3, max(1, diff_topo.max_deg))
    w_buf = zeros(T, max(1, diff_topo.max_deg))
    sh = clone_geometry_shadow(
        geom_work, bc_pdatas, mon_pdatas, wlsq_coeffs, diff_topo.max_deg)
    return (
        diff_topo = diff_topo,
        geom_work = geom_work,
        bc_pdatas = bc_pdatas,
        mon_pdatas = mon_pdatas,
        mon_map_idx = mon_map_idx,
        bc_match_idx = bc_match_idx,
        wlsq_coeffs = wlsq_coeffs,
        q_buf = q_buf,
        w_buf = w_buf,
        sh = sh
    )
end

function _compute_total_sensitivities!(
        dX::Matrix{Float64},
        dα_bc::Vector{Float64},
        mons_tuple::Tuple,
        obj_topo_idx::Int,
        ψ::Matrix{Float64},
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        bufs,
        bc_pack::BCParamPack,
        cfg::SimulationConfig,
        comm::MPI.Comm
)
    coords_dim = copy(dmesh.raw_mesh.coords)
    α_bc = copy(bc_pack.values_dim)
    fill!(dX, 0.0)
    fill!(dα_bc, 0.0)
    zero_geometry_shadow!(bufs.sh)

    dws = ResidualWorkspace(dmesh)
    _zero_workspace!(dws)
    R_buf = zeros(Float64, 5, disc.n_owned)
    dR_buf = zeros(Float64, 5, disc.n_owned)
    topo_vals = zeros(Float64, length(mons_tuple))
    dtopo_vals = zeros(Float64, length(mons_tuple))

    bc_offsets = bc_param_offsets(disc.bcs)
    Enzyme.autodiff(
        Reverse,
        _total_derivative_eval,
        Active,
        Duplicated(coords_dim, dX),
        Duplicated(α_bc, dα_bc),
        Duplicated(bufs.geom_work, bufs.sh.dgeom),
        Duplicated(bufs.bc_pdatas, bufs.sh.dbc),
        Duplicated(bufs.mon_pdatas, bufs.sh.dmon),
        Duplicated(bufs.wlsq_coeffs, bufs.sh.dwlsq),
        Duplicated(bufs.q_buf, bufs.sh.dq_buf),
        Duplicated(bufs.w_buf, bufs.sh.dw_buf),
        Duplicated(ws, dws),
        Duplicated(R_buf, dR_buf),
        Duplicated(topo_vals, dtopo_vals),
        Const(U),
        Const(ψ),
        Const(disc),
        Const(mons_tuple),
        Const(bufs.mon_map_idx),
        Const(bufs.bc_match_idx),
        Const(bc_offsets),
        Const(obj_topo_idx),
        Const(bufs.diff_topo),
        Const(cfg.physics.gradient),
        Const(comm)
    )

    halo_accumulate!(dX, disc.halo_plan, comm)
    if comm != MPI.COMM_NULL && !isempty(dα_bc)
        MPI.Allreduce!(dα_bc, +, comm)
    end
    return nothing
end

"""
    verify_adjoint_forward_ad(
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        monitor_mgr::MonitorManager,
        cfg::SimulationConfig,
        obj_name::AbstractString,
        dX_dir::Matrix{Float64},
        dα_bc_dir::Vector{Float64},
        comm::MPI.Comm = MPI.COMM_NULL;
        freeze_limiter::Bool = false,
    ) -> NamedTuple

Compute the exact Forward-AD direct tangent linear total derivative `dJ/dx` along
coordinate direction `dX_dir` (`3 × n_local`, exchanged from owned nodes) and non-geometric
BC parameter direction `dα_bc_dir`, for independent verification of discrete adjoint gradients.
When `freeze_limiter == true`, holds `ws.Ψ` fixed at the converged primal limiter state.
"""
function verify_adjoint_forward_ad(
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        monitor_mgr::MonitorManager,
        cfg::SimulationConfig,
        obj_name::AbstractString,
        dX_dir::Matrix{Float64},
        dα_bc_dir::Vector{Float64},
        comm::MPI.Comm = MPI.COMM_NULL;
        freeze_limiter::Bool = false
)
    obj_pos = 0
    for (k, orig) in enumerate(monitor_mgr.topo_order)
        if cfg.monitors[orig].name == obj_name
            obj_pos = k
            break
        end
    end
    obj_pos == 0 && error("Unknown monitor \"$obj_name\" in verify_adjoint_forward_ad.")

    mons_sub = monitor_mgr.resolved[1:obj_pos]
    diff_ws = _build_adjoint_diff_workspace(dmesh, disc, mons_sub, obj_pos, cfg)
    bc_pack = extract_bc_params(cfg)
    coords_dim = copy(dmesh.raw_mesh.coords)
    α_bc = copy(bc_pack.values_dim)
    vX = copy(dX_dir)
    halo_exchange!(vX, disc.halo_plan, comm)
    if freeze_limiter
        copyto!(diff_ws.act.ws.Ψ, ws.Ψ)
        halo_exchange!(diff_ws.act.ws.Ψ, disc.halo_plan, comm)
    end
    _zero_active_buffers!(diff_ws.dact)

    dJ_dα_partial = Enzyme.autodiff(
        Forward,
        _evaluate_active_residual_and_objective!,
        Duplicated,
        Duplicated(coords_dim, vX),
        Duplicated(α_bc, copy(dα_bc_dir)),
        Duplicated(diff_ws.act, diff_ws.dact),
        Const(U),
        Const(disc),
        Const(diff_ws.ctx),
        Const(comm),
        Const(freeze_limiter)
    )[1]
    dR_dα = diff_ws.dact.R_buf

    n_owned = disc.n_owned
    M1 = build_block_csr_pattern(disc.topo, n_owned)
    Δτ = ones(Float64, n_owned)
    assemble_jacobian_1st!(M1, U, Δτ, disc, comm; include_time_term = false)
    ilu = BlockILU0Preconditioner(M1)
    factorize!(ilu, M1)
    op_fwd = JFNKLinearOperator(
        U, Δτ, disc, ws; prec = ilu, comm = comm,
        order = disc.accuracy_order, include_time_term = false,
        exchange_halo = true, freeze_limiter = freeze_limiter
    )
    U_dot_owned = zeros(Float64, 5, n_owned)
    lin_cfg = cfg.solver.linear_solver
    lin_adj_cfg = LinearSolverConfig(
        lin_cfg.backend,
        lin_cfg.solver,
        cfg.solver.adjoint.restart,
        lin_cfg.preconditioner,
        ConstRelativeResidualDrop(cfg.solver.adjoint.tolerance),
        cfg.solver.adjoint.max_iterations
    )
    cfg_fwd = SimulationConfig(
        cfg.metadata, cfg.mesh, cfg.physics,
        SolverConfig(
            cfg.solver.parallel, lin_adj_cfg, cfg.solver.nonlinear_solver, cfg.solver.adjoint
        ),
        cfg.output, cfg.monitors
    )
    lin_res = solve_linear_system!(U_dot_owned, op_fwd, dR_dα, cfg_fwd)

    U_dot = zeros(Float64, 5, dmesh.n_local)
    U_dot[:, 1:n_owned] .= U_dot_owned
    halo_exchange!(U_dot, disc.halo_plan, comm)

    topo_vals2 = zeros(Float64, obj_pos)
    dtopo_vals2 = zeros(Float64, obj_pos)
    dJ_dU_Udot = Enzyme.autodiff(
        Forward,
        _evaluate_objective_root,
        Duplicated,
        Const(diff_ws.ctx.mons_tuple),
        Const(obj_pos),
        Duplicated(topo_vals2, dtopo_vals2),
        Duplicated(U, U_dot),
        Const(disc),
        Const(comm)
    )[1]

    dJ_total = dJ_dα_partial + dJ_dU_Udot
    dJ_glob = comm == MPI.COMM_NULL ? dJ_total : MPI.Allreduce(dJ_total, +, comm)
    return (
        dJ_total = dJ_glob,
        partial = dJ_dα_partial,
        tangent_state = dJ_dU_Udot,
        linear_converged = lin_res.converged,
        linear_iters = lin_res.n_iters
    )
end

function _adjoint_gmres_workspace(op::AdjointLinearOperator{T}, adj_cfg::AdjointSolverConfig) where {T}
    n_vec = 5 * op.disc.n_owned
    b = MPIVector{T}(Vector{T}(undef, n_vec), op.comm)
    b_empty = MPIVector{T}(T[], op.comm)
    kc = Krylov.KrylovConstructor(b; vm_empty = b_empty)
    mem = min(n_vec, adj_cfg.restart)
    return Krylov.GmresWorkspace(kc; memory = mem)
end

function _solve_adjoint_ptc!(
        ψ_owned::AbstractMatrix{Float64},
        op_steady::AdjointLinearOperator{Float64},
        rhs_mat::Matrix{Float64},
        U::Matrix{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        M1::BlockCSRMatrix{Float64},
        M1_T::BlockCSRMatrix{Float64},
        ilu_T::BlockILU0Preconditioner{Float64},
        Δτ::Vector{Float64},
        adj_cfg::AdjointSolverConfig,
        gmres_ws,
        comm::MPI.Comm;
        on_step = nothing
)::LinearSolveResult
    n_owned = disc.n_owned
    n_vec = 5 * n_owned
    fill!(ψ_owned, 0.0)

    b_mpi = MPIVector{Float64}(Vector{Float64}(undef, n_vec), comm)
    @inbounds for i in 1:n_owned
        off = 5 * (i - 1)
        for q in 1:5
            b_mpi.data[off + q] = rhs_mat[q, i]
        end
    end
    b_norm = Float64(norm(b_mpi))
    b_norm == 0.0 && return LinearSolveResult(true, 0, 0.0, 0.0, 0)

    Ax_vec = Vector{Float64}(undef, n_vec)
    r_adj_mat = Matrix{Float64}(undef, 5, n_owned)
    r_mpi = MPIVector{Float64}(Vector{Float64}(undef, n_vec), comm)
    Δψ_owned = Matrix{Float64}(undef, 5, n_owned)

    cfl = adj_cfg.ptc_cfl
    total_iters = 0
    total_evals = 0
    rel_res = 1.0
    abs_res = b_norm
    converged = false

    for step in 1:100
        compute_vjp!(Ax_vec, op_steady, vec(ψ_owned); apply_prec = false)
        total_evals += 1
        @inbounds for i in 1:n_owned
            off = 5 * (i - 1)
            for q in 1:5
                ri = rhs_mat[q, i] - Ax_vec[off + q]
                r_adj_mat[q, i] = ri
                r_mpi.data[off + q] = ri
            end
        end
        abs_res = Float64(norm(r_mpi))
        rel_res = abs_res / b_norm
        on_step !== nothing && on_step(total_iters, abs_res, rel_res, step - 1, cfl)
        if rel_res <= adj_cfg.tolerance
            converged = true
            break
        end

        compute_local_timestep!(Δτ, U, disc, cfl)
        assemble_jacobian_1st!(M1, U, Δτ, disc, comm; include_time_term = true)
        transpose_block_csr!(M1_T, M1)
        factorize!(ilu_T, M1_T)

        op_ptc = AdjointLinearOperator(
            U, Δτ, disc, ws;
            prec = ilu_T, comm = comm,
            order = disc.accuracy_order, include_time_term = true,
            exchange_halo = true, freeze_limiter = false
        )
        inner_rtol = cfl >= 1.0e8 ? min(0.1, adj_cfg.tolerance / max(rel_res, 1.0e-15)) :
                     1.0e-2
        inner_cfg = AdjointSolverConfig(
            adj_cfg.restart,
            adj_cfg.max_iterations,
            clamp(inner_rtol, adj_cfg.tolerance * 0.1, 0.1),
            adj_cfg.export_vtk,
            adj_cfg.vtk_prefix,
            adj_cfg.sensitivity_file,
            cfl
        )
        lin_step = _solve_adjoint_gmres!(Δψ_owned, op_ptc, r_adj_mat, inner_cfg, gmres_ws)
        total_iters += lin_step.n_iters
        total_evals += lin_step.jvp_evals
        @inbounds for i in eachindex(ψ_owned)
            ψ_owned[i] += Δψ_owned[i]
        end

        cfl = min(1.0e12, 4.0 * cfl)
        if !lin_step.converged && step >= 20 && rel_res > 0.5
            break
        end
    end

    return LinearSolveResult(converged, total_iters, rel_res, abs_res, total_evals)
end

"""
    solve_adjoints!(
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        monitor_mgr::MonitorManager,
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, ResidualLogger} = nothing,
    ) -> Vector{AdjointObjectiveResult}

Solve discrete adjoint linear systems `(∂R/∂U)ᵀ ψ = (∂J/∂U)ᵀ` and compute coupled
shape (`dJ/dX`) and non-geometric BC parameter (`dJ/dα_bc`) sensitivities using the
implicit-function formulation for all monitors in `cfg.monitors` marked with `adjoint: true`.
"""
function solve_adjoints!(
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        monitor_mgr::MonitorManager,
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, ResidualLogger} = nothing
)::Vector{AdjointObjectiveResult}
    adj_cfg = cfg.solver.adjoint
    n_owned = disc.n_owned
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    halo_exchange!(U, disc.halo_plan, comm)

    obj_positions = [k
                     for (k, orig) in enumerate(monitor_mgr.topo_order)
                     if
                     cfg.monitors[orig].adjoint]
    isempty(obj_positions) && return AdjointObjectiveResult[]

    logger !== nothing && log_info!(
        logger,
        "Starting discrete adjoint solve for $(length(obj_positions)) objective(s)..."
    )

    M1 = build_block_csr_pattern(disc.topo, n_owned)
    Δτ = ones(Float64, n_owned)
    M1_T = transpose_block_csr(M1)
    ilu_T = BlockILU0Preconditioner(M1_T)

    op_steady = AdjointLinearOperator(
        U, Δτ, disc, ws;
        prec = isfinite(adj_cfg.ptc_cfl) ? nothing : ilu_T,
        comm = comm,
        order = disc.accuracy_order,
        include_time_term = false,
        exchange_halo = true,
        freeze_limiter = false
    )
    if !isfinite(adj_cfg.ptc_cfl)
        assemble_jacobian_1st!(M1, U, Δτ, disc, comm; include_time_term = false)
        transpose_block_csr!(M1_T, M1)
        factorize!(ilu_T, M1_T)
    end
    gmres_ws = _adjoint_gmres_workspace(op_steady, adj_cfg)

    bc_pack = extract_bc_params(cfg)
    dU_obj = zeros(Float64, 5, dmesh.n_local)
    rhs_mat = zeros(Float64, 5, n_owned)
    dX = zeros(Float64, 3, dmesh.n_local)
    dα_bc = zeros(Float64, length(bc_pack.values_dim))

    adj_io = if is_root && !isempty(cfg.output.directory)
        mkpath(cfg.output.directory)
        io = open(joinpath(cfg.output.directory, "adjoint_history.csv"), "w")
        println(io, "objective,iter,abs_residual,rel_residual,ptc_step,cfl,wall_time_s")
        flush(io)
        io
    else
        nothing
    end

    results = AdjointObjectiveResult[]
    try
        for (obj_idx, obj_pos) in enumerate(obj_positions)
            t0 = time()
            orig_idx = monitor_mgr.topo_order[obj_pos]
            obj_name = cfg.monitors[orig_idx].name
            logger !== nothing && log_info!(
                logger,
                "Solving discrete adjoint [$(obj_idx)/$(length(obj_positions))]: $(obj_name)..."
            )
            mons_sub = monitor_mgr.resolved[1:obj_pos]
            mons_tuple = Tuple(mons_sub)
            bufs = _prepare_adjoint_diff_buffers(dmesh, disc, mons_sub, cfg)

            J_val = _compute_objective_dU!(dU_obj, mons_tuple, obj_pos, U, disc, comm)
            @inbounds for i in 1:n_owned, q in 1:5

                rhs_mat[q, i] = dU_obj[q, i]
            end

            logger !== nothing &&
                log_adjoint_header!(logger, obj_name, obj_idx, length(obj_positions))
            last_logged_iter = Ref(-1)
            ψ = zeros(Float64, 5, dmesh.n_local)
            lin_res = if isfinite(adj_cfg.ptc_cfl)
                step_cb = (adj_io === nothing && logger === nothing) ? nothing :
                          (it, abs_r, rel_r, ptc_step, cfl_val) -> begin
                    elapsed = time() - t0
                    if adj_io !== nothing
                        println(
                            adj_io,
                            @sprintf("%s,%d,%.12e,%.12e,%d,%.6e,%.4f",
                                obj_name, it, abs_r, rel_r, ptc_step, cfl_val, elapsed)
                        )
                        flush(adj_io)
                    end
                    if logger !== nothing
                        log_adjoint_iter!(
                            logger, it, abs_r, rel_r, elapsed;
                            ptc_step = ptc_step, cfl = cfl_val
                        )
                        last_logged_iter[] = it
                    end
                end
                res_ptc = _solve_adjoint_ptc!(
                    view(ψ, :, 1:n_owned), op_steady, rhs_mat, U, disc, ws,
                    M1, M1_T, ilu_T, Δτ, adj_cfg, gmres_ws, comm;
                    on_step = step_cb
                )
                logger !== nothing && log_adjoint_footer!(logger)
                res_ptc
            else
                iter_cb = (adj_io === nothing && logger === nothing) ? nothing :
                          (it, abs_r, rel_r) -> begin
                    elapsed = time() - t0
                    if adj_io !== nothing
                        println(
                            adj_io,
                            @sprintf("%s,%d,%.12e,%.12e,%d,%.6e,%.4f",
                                obj_name, it, abs_r, rel_r, 0, Inf, elapsed)
                        )
                        flush(adj_io)
                    end
                    if logger !== nothing &&
                       (it == 0 || mod(it, 20) == 0 || rel_r <= adj_cfg.tolerance)
                        log_adjoint_iter!(logger, it, abs_r, rel_r, elapsed)
                        last_logged_iter[] = it
                    end
                end
                res_gmres = _solve_adjoint_gmres!(
                    view(ψ, :, 1:n_owned), op_steady, rhs_mat, adj_cfg, gmres_ws;
                    on_iter = iter_cb
                )
                if logger !== nothing
                    if last_logged_iter[] != res_gmres.n_iters
                        log_adjoint_iter!(
                            logger, res_gmres.n_iters, res_gmres.abs_residual,
                            res_gmres.rel_residual, time() - t0
                        )
                    end
                    log_adjoint_footer!(logger)
                end
                res_gmres
            end
            halo_exchange!(ψ, disc.halo_plan, comm)

            _compute_total_sensitivities!(
                dX, dα_bc, mons_tuple, obj_pos, ψ, U, dmesh,
                disc, ws, bufs, bc_pack, cfg, comm
            )

            bc_sens = Tuple{String, Float64, String}[(bc_pack.meta[k].key, dα_bc[k],
                                                         bc_pack.meta[k].unit)
                                                     for k in eachindex(bc_pack.meta)]
            dt = time() - t0
            res = AdjointObjectiveResult(
                obj_name,
                J_val,
                lin_res.converged,
                lin_res.n_iters,
                lin_res.rel_residual,
                dt,
                ψ,
                copy(dX),
                bc_sens
            )
            push!(results, res)

            logger !== nothing && log_info!(
                logger,
                @sprintf("Adjoint[%s]: J=%.6e, converged=%s, iters=%d, rel_res=%.3e, wall=%.2fs",
                    obj_name, J_val, string(lin_res.converged), lin_res.n_iters,
                    lin_res.rel_residual, dt)
            )
        end
    finally
        adj_io !== nothing && close(adj_io)
    end

    if adj_cfg.export_vtk
        vtk_base = isempty(adj_cfg.vtk_prefix) ? "adjoint_" * cfg.output.vtk_prefix :
                   adj_cfg.vtk_prefix
        vtk_prefix = joinpath(cfg.output.directory, vtk_base)
        export_adjoint_vtk(vtk_prefix, dmesh, disc, results, comm)
        logger !== nothing && log_info!(logger, "Exported adjoint VTK to $(vtk_prefix)...")
    end

    if !isempty(adj_cfg.sensitivity_file)
        sens_base = joinpath(cfg.output.directory, adj_cfg.sensitivity_file)
        export_adjoint_sensitivities(sens_base, results, comm)
        logger !== nothing &&
            log_info!(logger, "Exported adjoint sensitivities to $(sens_base).{yml,csv}.")
    end

    return results
end

function _fwd_RJ_eval!(
        R_out::Matrix{Float64},
        coords_in::Matrix{Float64},
        α_bc_in::Vector{Float64},
        geom_nd::DualGeometry{Float64},
        bc_pdatas::Vector{BoundaryPatchData{Float64}},
        mon_pdatas::Vector{BoundaryPatchData{Float64}},
        wlsq_coeffs::Matrix{Float64},
        q_buf::Matrix{Float64},
        w_buf::Vector{Float64},
        ws_in::ResidualWorkspace{Float64},
        topo_vals::Vector{Float64},
        U::Matrix{Float64},
        disc::SpatialDiscretization{Float64},
        mons_tuple::Tuple,
        mon_map_idx::Vector{Int},
        bc_match_idx::Vector{Int},
        bc_offsets::Vector{Int},
        obj_pos::Int,
        diff_topo::GeometryDiffTopology,
        grad_cfg::WLSQGradientConfig,
        comm::MPI.Comm
)::Float64
    recompute_geometry_and_wlsq!(
        geom_nd, bc_pdatas, mon_pdatas, wlsq_coeffs, coords_in,
        diff_topo, disc.wlsq, grad_cfg, disc.ref, q_buf, w_buf
    )
    _compute_residual_active!(
        R_out, U, disc, geom_nd, bc_pdatas, wlsq_coeffs, α_bc_in, ws_in, comm
    )
    _eval_mon_tuple_active!(
        topo_vals, mons_tuple, 1, mon_map_idx, bc_match_idx,
        geom_nd, bc_pdatas, mon_pdatas, α_bc_in, bc_offsets, U, disc, comm
    )
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    return is_root ? topo_vals[obj_pos] : 0.0
end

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
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> NamedTuple

Compute the exact Forward-AD direct tangent linear total derivative `dJ/dx` along
coordinate direction `dX_dir` (`3 × n_local`, exchanged from owned nodes) and non-geometric
BC parameter direction `dα_bc_dir`, for independent verification of discrete adjoint gradients.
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
        comm::MPI.Comm = MPI.COMM_NULL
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
    mons_tuple = Tuple(mons_sub)
    bufs = _prepare_adjoint_diff_buffers(dmesh, disc, mons_sub, cfg)
    bc_pack = extract_bc_params(cfg)
    coords_dim = copy(dmesh.raw_mesh.coords)
    α_bc = copy(bc_pack.values_dim)
    vX = copy(dX_dir)
    halo_exchange!(vX, disc.halo_plan, comm)

    bc_offsets = bc_param_offsets(disc.bcs)
    zero_geometry_shadow!(bufs.sh)
    dws = ResidualWorkspace(dmesh)
    _zero_workspace!(dws)
    R_out = zeros(Float64, 5, disc.n_owned)
    dR_dα = zeros(Float64, 5, disc.n_owned)
    topo_vals = zeros(Float64, obj_pos)
    dtopo_vals = zeros(Float64, obj_pos)

    dJ_dα_partial = Enzyme.autodiff(
        Forward,
        _fwd_RJ_eval!,
        Duplicated,
        Duplicated(R_out, dR_dα),
        Duplicated(coords_dim, vX),
        Duplicated(α_bc, copy(dα_bc_dir)),
        Duplicated(bufs.geom_work, bufs.sh.dgeom),
        Duplicated(bufs.bc_pdatas, bufs.sh.dbc),
        Duplicated(bufs.mon_pdatas, bufs.sh.dmon),
        Duplicated(bufs.wlsq_coeffs, bufs.sh.dwlsq),
        Duplicated(bufs.q_buf, bufs.sh.dq_buf),
        Duplicated(bufs.w_buf, bufs.sh.dw_buf),
        Duplicated(ws, dws),
        Duplicated(topo_vals, dtopo_vals),
        Const(U),
        Const(disc),
        Const(mons_tuple),
        Const(bufs.mon_map_idx),
        Const(bufs.bc_match_idx),
        Const(bc_offsets),
        Const(obj_pos),
        Const(bufs.diff_topo),
        Const(cfg.physics.gradient),
        Const(comm)
    )[1]

    n_owned = disc.n_owned
    M1 = build_block_csr_pattern(disc.topo, n_owned)
    Δτ = ones(Float64, n_owned)
    assemble_jacobian_1st!(M1, U, Δτ, disc, comm; include_time_term = false)
    ilu = BlockILU0Preconditioner(M1)
    factorize!(ilu, M1)
    op_fwd = JFNKLinearOperator(
        U, Δτ, disc, ws; prec = ilu, comm = comm,
        order = disc.accuracy_order, include_time_term = false,
        exchange_halo = true, freeze_limiter = false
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
        SolverConfig(cfg.solver.parallel, lin_adj_cfg, cfg.solver.nonlinear_solver, cfg.solver.adjoint),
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
        Const(mons_tuple),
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

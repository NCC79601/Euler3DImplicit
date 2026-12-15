function _make_adjoint_step_callback(
        obj_name::AbstractString,
        t0::Float64,
        adj_io::Union{Nothing, IOStream},
        logger::Union{Nothing, SolverLogger},
        adj_iters::Vector{Float64},
        adj_rels::Vector{Float64},
        last_logged_iter::Ref{Int}
)
    adj_io === nothing && logger === nothing && return nothing
    return (it, abs_r, rel_r, ptc_step, cfl_val) -> begin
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
            push!(adj_iters, Float64(it))
            push!(adj_rels, Float64(rel_r))
            log_adjoint_iter!(
                logger, it, abs_r, rel_r, elapsed;
                ptc_step = ptc_step, cfl = cfl_val
            )
            last_logged_iter[] = it
        end
    end
end

function _make_adjoint_iter_callback(
        obj_name::AbstractString,
        t0::Float64,
        tol::Float64,
        adj_io::Union{Nothing, IOStream},
        logger::Union{Nothing, SolverLogger},
        adj_iters::Vector{Float64},
        adj_rels::Vector{Float64},
        last_logged_iter::Ref{Int}
)
    adj_io === nothing && logger === nothing && return nothing
    return (it, abs_r, rel_r) -> begin
        elapsed = time() - t0
        if adj_io !== nothing
            println(
                adj_io,
                @sprintf("%s,%d,%.12e,%.12e,%d,%.6e,%.4f",
                    obj_name, it, abs_r, rel_r, 0, Inf, elapsed)
            )
            flush(adj_io)
        end
        if logger !== nothing
            push!(adj_iters, Float64(it))
            push!(adj_rels, Float64(rel_r))
            if it == 0 || mod(it, 20) == 0 || rel_r <= tol
                log_adjoint_iter!(logger, it, abs_r, rel_r, elapsed)
                last_logged_iter[] = it
            end
        end
    end
end

function _solve_adjoint_objective!(
        obj_idx::Int,
        n_objs::Int,
        obj_pos::Int,
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        monitor_mgr::MonitorManager,
        cfg::SimulationConfig,
        op_steady::AdjointLinearOperator{Float64},
        M1_T_base::BlockCSRMatrix{Float64},
        M1_T::BlockCSRMatrix{Float64},
        ilu_T::BlockILU0Preconditioner{Float64},
        Δτ::Vector{Float64},
        krylov_ws,
        bc_pack::BCParamPack,
        dU_obj::Matrix{Float64},
        rhs_mat::Matrix{Float64},
        dX::Matrix{Float64},
        dα_bc::Vector{Float64},
        adj_io::Union{Nothing, IOStream},
        logger::Union{Nothing, SolverLogger},
        freeze_limiter::Bool,
        comm::MPI.Comm
)::AdjointObjectiveResult
    t0 = time()
    adj_cfg = cfg.solver.adjoint
    n_owned = disc.n_owned
    orig_idx = monitor_mgr.topo_order[obj_pos]
    obj_name = cfg.monitors[orig_idx].name
    logger !== nothing && log_info!(
        logger, "Solving discrete adjoint [$(obj_idx)/$(n_objs)]: $(obj_name)..."
    )

    mons_sub = monitor_mgr.resolved[1:obj_pos]
    diff_ws = _build_adjoint_diff_workspace(dmesh, disc, mons_sub, obj_pos, cfg)
    J_val = _compute_objective_dU!(dU_obj, diff_ws.ctx.mons_tuple, obj_pos, U, disc, comm)
    @inbounds for i in 1:n_owned, q in 1:5

        rhs_mat[q, i] = dU_obj[q, i]
    end

    logger !== nothing && log_adjoint_header!(logger, obj_name, obj_idx, n_objs)
    last_logged_iter = Ref(-1)
    adj_iters = Float64[]
    adj_rels = Float64[]
    ψ = zeros(Float64, 5, dmesh.n_local)

    lin_res = if adj_cfg.ptc !== nothing
        step_cb = _make_adjoint_step_callback(
            obj_name, t0, adj_io, logger, adj_iters, adj_rels, last_logged_iter
        )
        res_ptc = _solve_adjoint_ptc!(
            view(ψ, :, 1:n_owned), op_steady, rhs_mat, U, disc, ws,
            M1_T_base, M1_T, ilu_T, Δτ, adj_cfg, krylov_ws, comm;
            freeze_limiter = freeze_limiter, on_step = step_cb
        )
        logger !== nothing && log_adjoint_footer!(logger)
        res_ptc
    else
        iter_cb = _make_adjoint_iter_callback(
            obj_name, t0, adj_cfg.tolerance, adj_io, logger,
            adj_iters, adj_rels, last_logged_iter
        )
        res_krylov = _solve_right_preconditioned_krylov!(
            view(ψ, :, 1:n_owned), op_steady, rhs_mat, 1.0,
            adj_cfg.tolerance, adj_cfg.max_iterations, krylov_ws;
            on_iter = iter_cb
        )
        if logger !== nothing
            if last_logged_iter[] != res_krylov.n_iters
                if isempty(adj_iters) || adj_iters[end] != Float64(res_krylov.n_iters)
                    push!(adj_iters, Float64(res_krylov.n_iters))
                    push!(adj_rels, Float64(res_krylov.rel_residual))
                end
                log_adjoint_iter!(
                    logger, res_krylov.n_iters, res_krylov.abs_residual,
                    res_krylov.rel_residual, time() - t0
                )
            end
            log_adjoint_footer!(logger)
        end
        res_krylov
    end

    halo_exchange!(ψ, disc.halo_plan, comm)
    _compute_total_derivatives!(
        dX, dα_bc, ψ, U, dmesh, disc, diff_ws, bc_pack, comm;
        ws = ws, freeze_limiter = freeze_limiter
    )

    bc_derivs = Tuple{String, Float64, String}[(bc_pack.meta[k].key, dα_bc[k],
                                                   bc_pack.meta[k].unit)
                                               for k in eachindex(bc_pack.meta)]
    dt = time() - t0
    if logger !== nothing
        log_info!(
            logger,
            @sprintf("Adjoint[%s]: J=%.6e, converged=%s, iters=%d, rel_res=%.3e, wall=%.2fs",
                obj_name, J_val, string(lin_res.converged), lin_res.n_iters,
                lin_res.rel_residual, dt)
        )
        log_adjoint_plot!(logger, obj_name, adj_iters, adj_rels)
    end
    return AdjointObjectiveResult(;
        name = obj_name,
        value = J_val,
        converged = lin_res.converged,
        n_iters = lin_res.n_iters,
        rel_residual = lin_res.rel_residual,
        wall_time_s = dt,
        ψ = ψ,
        dJ_dX = copy(dX),
        bc_derivatives = bc_derivs
    )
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
        logger::Union{Nothing, SolverLogger} = nothing,
        freeze_limiter::Bool = false,
    ) -> Vector{AdjointObjectiveResult}

Solve discrete adjoint linear systems `(∂R/∂U)ᵀ ψ = (∂J/∂U)ᵀ` and compute coupled
shape (`dJ/dX`) and non-geometric BC parameter (`dJ/dα_bc`) derivatives using the
implicit-function formulation for all monitors in `cfg.monitors` marked with `adjoint: true`.
When `freeze_limiter == true`, differentiates the exact converged frozen-limiter operator
holding `ws.Ψ` fixed.
"""
function solve_adjoints!(
        U::Matrix{Float64},
        dmesh::DistributedMesh{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        monitor_mgr::MonitorManager,
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, SolverLogger} = nothing,
        freeze_limiter::Bool = false
)::Vector{AdjointObjectiveResult}
    adj_cfg = cfg.solver.adjoint
    n_owned = disc.n_owned
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    n_ranks = comm == MPI.COMM_NULL ? 1 : MPI.Comm_size(comm)
    halo_exchange!(U, disc.halo_plan, comm)
    if freeze_limiter && disc.accuracy_order == 2
        halo_exchange!(ws.Ψ, disc.halo_plan, comm)
    end

    obj_positions = [k
                     for (k, orig) in enumerate(monitor_mgr.topo_order)
                     if
                     cfg.monitors[orig].adjoint]
    isempty(obj_positions) && return AdjointObjectiveResult[]

    t_adj_start = time()
    if logger !== nothing
        log_info!(
            logger,
            "Starting discrete adjoint solve for $(length(obj_positions)) objective(s) (detailed log: adjoint_solver.log)..."
        )
        open_adjoint_log!(logger)
    end
    results = AdjointObjectiveResult[]
    adj_io = nothing
    try
        if logger !== nothing
            log_adjoint_banner!(logger, length(obj_positions))
            log_info!(
                logger,
                "Starting discrete adjoint solve for $(length(obj_positions)) objective(s)..."
            )
        end
        if is_root && !isempty(cfg.output.directory)
            _write_adjoint_meta(
                cfg.output.directory, cfg.metadata.name, "Running", n_ranks,
                dmesh.n_global_dofs, length(obj_positions), results, 0.0,
                query_memory_mib(MPI.COMM_NULL).rss_total_mib
            )
        end

        use_ptc = adj_cfg.ptc !== nothing
        M1 = build_block_csr_pattern(disc.topo, n_owned)
        Δτ = ones(Float64, n_owned)
        M1_T_base = transpose_block_csr(M1)
        M1_T = transpose_block_csr(M1)
        ilu_T = BlockILU0Preconditioner(M1_T)

        # Assemble steady 1st-order Jacobian once and reuse M1_T_base across all objectives & PTC steps.
        assemble_jacobian_1st!(M1, U, Δτ, disc, comm; include_time_term = false)
        transpose_block_csr!(M1_T_base, M1)
        if !use_ptc
            copyto!(M1_T.blocks, M1_T_base.blocks)
            factorize!(ilu_T, M1_T)
        end

        op_steady = AdjointLinearOperator(
            U, Δτ, disc, ws;
            prec = use_ptc ? nothing : ilu_T,
            comm = comm,
            order = disc.accuracy_order,
            include_time_term = false,
            exchange_halo = true,
            freeze_limiter = freeze_limiter
        )
        solver_upper = uppercase(adj_cfg.solver)
        krylov_ws = if solver_upper == "BICGSTAB"
            KrylovBicgstabWorkspace(op_steady)
        elseif solver_upper == "GMRES"
            KrylovGmresWorkspace(op_steady, adj_cfg)
        else
            error("Adjoint linear solver \"$(adj_cfg.solver)\" is not supported (use \"GMRES\" or \"BiCGSTAB\").")
        end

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

        for (obj_idx, obj_pos) in enumerate(obj_positions)
            res = _solve_adjoint_objective!(
                obj_idx, length(obj_positions), obj_pos,
                U, dmesh, disc, ws, monitor_mgr, cfg,
                op_steady, M1_T_base, M1_T, ilu_T, Δτ, krylov_ws, bc_pack,
                dU_obj, rhs_mat, dX, dα_bc, adj_io, logger, freeze_limiter, comm
            )
            push!(results, res)

            if is_root && !isempty(cfg.output.directory)
                _write_adjoint_meta(
                    cfg.output.directory, cfg.metadata.name, "Running", n_ranks,
                    dmesh.n_global_dofs, length(obj_positions), results,
                    time() - t_adj_start, query_memory_mib(MPI.COMM_NULL).rss_total_mib
                )
            end
        end

        if adj_cfg.export_vtk
            vtk_base = isempty(adj_cfg.vtk_prefix) ? "adjoint_" * cfg.output.vtk_prefix :
                       adj_cfg.vtk_prefix
            vtk_prefix = joinpath(cfg.output.directory, vtk_base)
            export_adjoint_vtk(vtk_prefix, dmesh, disc, results, comm)
            logger !== nothing &&
                log_info!(logger, "Exported adjoint VTK to $(vtk_prefix)...")
        end

        if !isempty(adj_cfg.derivative_file)
            deriv_base = joinpath(cfg.output.directory, adj_cfg.derivative_file)
            export_adjoint_derivatives(deriv_base, results, comm)
            logger !== nothing &&
                log_info!(logger, "Exported adjoint derivatives to $(deriv_base).{yml,csv}.")
        end

        rss_end = query_memory_mib(comm).rss_total_mib
        if is_root && !isempty(cfg.output.directory)
            n_conv = count(r -> r.converged, results)
            adj_status = n_conv == length(results) ? "CONVERGED" :
                         (n_conv > 0 ? "PARTIAL" : "FAILED")
            _write_adjoint_meta(
                cfg.output.directory, cfg.metadata.name, adj_status, n_ranks,
                dmesh.n_global_dofs, length(obj_positions), results,
                time() - t_adj_start, rss_end
            )
        end
    finally
        adj_io !== nothing && close(adj_io)
        logger !== nothing && close_adjoint_log!(logger)
    end

    if logger !== nothing
        n_conv = count(r -> r.converged, results)
        tot_gmres = sum(r.n_iters for r in results; init = 0)
        log_info!(
            logger,
            @sprintf("Discrete adjoint solve finished: %d/%d converged, total_GMRES=%d, wall=%.2fs (details in adjoint_solver.log).",
                n_conv, length(results), tot_gmres, time() - t_adj_start)
        )
    end

    return results
end

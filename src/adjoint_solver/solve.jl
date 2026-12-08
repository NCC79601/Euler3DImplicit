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
        logger::Union{Nothing, SolverLogger} = nothing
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

    logger !== nothing && open_adjoint_log!(logger)
    results = AdjointObjectiveResult[]
    adj_io = nothing
    try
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
        gmres_ws = KrylovGmresWorkspace(op_steady, adj_cfg)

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
            t0 = time()
            orig_idx = monitor_mgr.topo_order[obj_pos]
            obj_name = cfg.monitors[orig_idx].name
            logger !== nothing && log_info!(
                logger,
                "Solving discrete adjoint [$(obj_idx)/$(length(obj_positions))]: $(obj_name)..."
            )
            mons_sub = monitor_mgr.resolved[1:obj_pos]
            diff_ws = _build_adjoint_diff_workspace(dmesh, disc, mons_sub, obj_pos, cfg)

            J_val = _compute_objective_dU!(
                dU_obj, diff_ws.ctx.mons_tuple, obj_pos, U, disc, comm
            )
            @inbounds for i in 1:n_owned, q in 1:5

                rhs_mat[q, i] = dU_obj[q, i]
            end

            logger !== nothing &&
                log_adjoint_header!(logger, obj_name, obj_idx, length(obj_positions))
            last_logged_iter = Ref(-1)
            adj_iters = Float64[]
            adj_rels = Float64[]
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
                        push!(adj_iters, Float64(it))
                        push!(adj_rels, Float64(rel_r))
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
                    if logger !== nothing
                        push!(adj_iters, Float64(it))
                        push!(adj_rels, Float64(rel_r))
                        if it == 0 || mod(it, 20) == 0 || rel_r <= adj_cfg.tolerance
                            log_adjoint_iter!(logger, it, abs_r, rel_r, elapsed)
                            last_logged_iter[] = it
                        end
                    end
                end
                res_gmres = _solve_adjoint_gmres!(
                    view(ψ, :, 1:n_owned), op_steady, rhs_mat, adj_cfg, gmres_ws;
                    on_iter = iter_cb
                )
                if logger !== nothing
                    if last_logged_iter[] != res_gmres.n_iters
                        if isempty(adj_iters) ||
                           adj_iters[end] != Float64(res_gmres.n_iters)
                            push!(adj_iters, Float64(res_gmres.n_iters))
                            push!(adj_rels, Float64(res_gmres.rel_residual))
                        end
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
                dX, dα_bc, ψ, U, dmesh, disc, diff_ws, bc_pack, comm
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

            if logger !== nothing
                log_info!(
                    logger,
                    @sprintf("Adjoint[%s]: J=%.6e, converged=%s, iters=%d, rel_res=%.3e, wall=%.2fs",
                        obj_name, J_val, string(lin_res.converged), lin_res.n_iters,
                        lin_res.rel_residual, dt)
                )
                log_adjoint_plot!(logger, obj_name, adj_iters, adj_rels)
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

        if !isempty(adj_cfg.sensitivity_file)
            sens_base = joinpath(cfg.output.directory, adj_cfg.sensitivity_file)
            export_adjoint_sensitivities(sens_base, results, comm)
            logger !== nothing &&
                log_info!(logger, "Exported adjoint sensitivities to $(sens_base).{yml,csv}.")
        end
    finally
        adj_io !== nothing && close(adj_io)
        logger !== nothing && close_adjoint_log!(logger)
    end

    return results
end

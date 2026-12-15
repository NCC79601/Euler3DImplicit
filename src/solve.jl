function _override_output_dir(
        cfg::SimulationConfig,
        output_dir::AbstractString
)::SimulationConfig
    dir = abspath(output_dir)
    out = cfg.output
    new_out = OutputConfig(
        dir,
        out.vtk_prefix,
        out.write_vtk,
        isempty(out.log_file) ? "" : joinpath(dir, basename(out.log_file)),
        isempty(out.history_file) ? "" : joinpath(dir, basename(out.history_file)),
        isempty(out.monitor_file) ? "" : joinpath(dir, basename(out.monitor_file)),
        out.print_interval,
        out.monitor_interval,
        out.header_interval,
        out.terminal_plot
    )
    return SimulationConfig(
        cfg.metadata, cfg.mesh, cfg.physics, cfg.solver, new_out, cfg.monitors
    )
end

"""
    solve(
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true,
        output_dir::Union{Nothing, AbstractString} = nothing,
    )
    solve(
        cfg_path::AbstractString,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true,
        output_dir::Union{Nothing, AbstractString} = nothing,
    )

Execute the complete end-to-end JFNK simulation pipeline: mesh distribution, spatial
discretization, flow initialization, Newton-PTC steady solve, VTK solution export, and
discrete adjoint derivative analysis when any monitor specifies `adjoint: true`.
"""
function solve(
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true,
        output_dir::Union{Nothing, AbstractString} = nothing
)
    eff_cfg = output_dir === nothing ? cfg : _override_output_dir(cfg, output_dir)

    n_ranks = comm == MPI.COMM_NULL ? 1 : MPI.Comm_size(comm)
    if n_ranks > 1
        LinearAlgebra.BLAS.set_num_threads(1)
    end
    logger = SolverLogger(eff_cfg, comm; print_stdout = print_stdout)
    monitor_mgr = nothing
    try
        if eff_cfg.solver.parallel.processes > 1 && n_ranks == 1
            log_warn!(
                logger,
                "Config specifies `solver.parallel.processes = $(eff_cfg.solver.parallel.processes)` but Julia was launched on 1 rank. Use `julia --project=. scripts/run.jl <config.yml>` or `mpiexec` for MPI parallelism."
            )
        end

        t0 = time()
        log_info!(
            logger,
            "Reading mesh, matching periodic pairs & partitioning across $(n_ranks) rank(s)..."
        )
        dmesh = distribute_mesh(eff_cfg, comm)
        log_info!(
            logger,
            @sprintf("Distributed mesh ready: global_DOFs=%d (%.2fs).", dmesh.n_global_dofs,
                time() - t0)
        )

        t1 = time()
        log_info!(logger, "Building median-dual geometry, WLSQ operators & boundary patches...")
        disc = build_spatial_discretization(dmesh, eff_cfg, comm)
        ws = ResidualWorkspace(dmesh)
        U = Matrix{Float64}(undef, 5, dmesh.n_local)
        initialize_flow!(U, eff_cfg, disc)
        monitor_mgr = isempty(eff_cfg.monitors) ? nothing :
                      MonitorManager(dmesh, disc, eff_cfg, comm)
        log_info!(
            logger,
            @sprintf("Spatial discretization & flow initialization ready (%.2fs).",
                time() - t1)
        )

        result = solve_steady!(
            U, disc, ws, eff_cfg, comm; logger = logger, monitor_manager = monitor_mgr
        )

        vtk_files = String[]
        if eff_cfg.output.write_vtk
            t2 = time()
            vtk_prefix = joinpath(eff_cfg.output.directory, eff_cfg.output.vtk_prefix)
            log_info!(logger, "Exporting dimensional VTK solution to $(vtk_prefix)...")
            vtk_files = export_solution_vtk(vtk_prefix, dmesh, disc, U, comm)
            log_info!(logger, @sprintf("VTK export completed in %.2fs.", time() - t2))
        end

        adj_results = AdjointObjectiveResult[]
        if has_adjoint_monitors(eff_cfg)
            if result.converged && monitor_mgr !== nothing
                adj_results = solve_adjoints!(
                    U, dmesh, disc, ws, monitor_mgr, eff_cfg, comm;
                    logger = logger, freeze_limiter = result.limiter_frozen
                )
            else
                log_warn!(
                    logger,
                    "Skipping discrete adjoint solve because the primal steady-state solve did not converge."
                )
            end
        end

        return (
            dmesh = dmesh,
            disc = disc,
            U = U,
            result = result,
            monitors = monitor_mgr,
            adjoint = adj_results,
            vtk_files = vtk_files
        )
    finally
        monitor_mgr !== nothing && close_monitors!(monitor_mgr)
        close_logger!(logger)
    end
end

function solve(
        cfg_path::AbstractString,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true,
        output_dir::Union{Nothing, AbstractString} = nothing
)
    cfg = load_config(cfg_path)
    return solve(cfg, comm; print_stdout = print_stdout, output_dir = output_dir)
end

"""
    NonlinearHistoryEntry

Per-iteration convergence telemetry recorded by [`ResidualLogger`](@ref) and returned in
[`NonlinearSolveResult`](@ref).
"""
struct NonlinearHistoryEntry
    iter::Int
    cfl::Float64
    norm_R::Float64
    rel_R::Float64
    eq_norms::SVector{5, Float64}
    α::Float64
    gmres_iters::Int
    jvp_evals::Int
    pc_rebuilt::Bool
    wall_time_s::Float64
end

"""
    NonlinearSolveResult

Summary returned by [`solve_steady!`](@ref), containing convergence status, final global
and per-equation residuals, iteration counts, wall time, and full iteration history.
"""
struct NonlinearSolveResult
    converged::Bool
    n_iters::Int
    final_cfl::Float64
    norm_R0::Float64
    final_norm_R::Float64
    final_rel_R::Float64
    final_eq_norms::SVector{5, Float64}
    total_gmres_iters::Int
    total_jvp_evals::Int
    total_pc_rebuilds::Int
    wall_time_s::Float64
    history::Vector{NonlinearHistoryEntry}
end

const _LOG_DASHBOARD_INCLUDED = true

"""
    ResidualLogger

Rank-0 convergence logger producing structured terminal/file logs (`solver.log`), full-
precision CSV history (`residuals.csv`), Unicode Braille terminal plots, and atomic self-
contained HTML convergence dashboards (`convergence.html`).
"""
mutable struct ResidualLogger
    is_root::Bool
    out_cfg::OutputConfig
    print_stdout::Bool
    log_io::Union{Nothing, IOStream}
    csv_io::Union{Nothing, IOStream}
    history::Vector{NonlinearHistoryEntry}
end

function ResidualLogger(
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true
)
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    out_cfg = cfg.output
    log_io = nothing
    csv_io = nothing

    if is_root
        mkpath(out_cfg.directory)
        if !isempty(out_cfg.log_file)
            mkpath(dirname(out_cfg.log_file))
            log_io = open(out_cfg.log_file, "w")
        end
        if !isempty(out_cfg.history_file)
            mkpath(dirname(out_cfg.history_file))
            csv_io = open(out_cfg.history_file, "w")
            println(
                csv_io,
                "iter,cfl,norm_R,rel_R,norm_rho,norm_rhou,norm_rhov,norm_rhow,norm_rhoE,alpha,gmres_iters,jvp_evals,pc_rebuilt,wall_time_s"
            )
            flush(csv_io)
        end
    end

    return ResidualLogger(
        is_root, out_cfg, print_stdout, log_io, csv_io, NonlinearHistoryEntry[])
end

function _emit_line(logger::ResidualLogger, msg::String)
    if logger.print_stdout
        println(msg)
        flush(stdout)
    end
    if logger.log_io !== nothing
        println(logger.log_io, msg)
        flush(logger.log_io)
    end
    return nothing
end

function log_header!(logger::ResidualLogger, n_ranks::Int, n_dofs::Int)
    logger.is_root || return nothing
    _emit_line(
        logger,
        @sprintf("Euler3DImplicit Newton-PTC | ranks=%d | global_DOFs=%d", n_ranks, n_dofs)
    )
    _emit_line(
        logger,
        " Iter |     CFL    |  ||R||_2   |  Rel ||R|| |   R_rho    |  R_rhou   |  R_rhoE   |  alpha  | GMRES |  JVP  | PC |  Time(s)"
    )
    _emit_line(logger, repeat("-", 119))
    return nothing
end

function log_step!(
        logger::ResidualLogger,
        entry::NonlinearHistoryEntry;
        force_print::Bool = false,
        status_label::String = "Running"
)
    push!(logger.history, entry)
    logger.is_root || return nothing

    if logger.csv_io !== nothing
        @printf(logger.csv_io,
            "%d,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.8e,%d,%d,%d,%.6f\n",
            entry.iter,
            entry.cfl,
            entry.norm_R,
            entry.rel_R,
            entry.eq_norms[1],
            entry.eq_norms[2],
            entry.eq_norms[3],
            entry.eq_norms[4],
            entry.eq_norms[5],
            entry.α,
            entry.gmres_iters,
            entry.jvp_evals,
            entry.pc_rebuilt ? 1 : 0,
            entry.wall_time_s)
        flush(logger.csv_io)
    end

    if force_print || entry.iter == 0 || mod(entry.iter, logger.out_cfg.print_interval) == 0
        pc_flag = entry.pc_rebuilt ? "Y" : "-"
        msg = @sprintf("%5d | %10.3e | %10.3e | %10.3e | %10.3e | %9.2e | %9.2e | %7.4f | %5d | %5d | %2s | %7.2f",
            entry.iter,
            entry.cfl,
            entry.norm_R,
            entry.rel_R,
            entry.eq_norms[1],
            entry.eq_norms[2],
            entry.eq_norms[5],
            entry.α,
            entry.gmres_iters,
            entry.jvp_evals,
            pc_flag,
            entry.wall_time_s)
        _emit_line(logger, msg)
    end

    _write_html_report(logger, status_label)
    return nothing
end

function finalize_logger!(logger::ResidualLogger, result::NonlinearSolveResult)
    logger.is_root || return nothing
    status = result.converged ? "CONVERGED" : "STOPPED"
    _emit_line(logger, repeat("-", 119))
    _emit_line(
        logger,
        @sprintf("Finished (%s): iters=%d, rel_R=%.3e, final_CFL=%.3e, total_GMRES=%d, total_JVP=%d, PC_rebuilds=%d, wall=%.2fs",
            status,
            result.n_iters,
            result.final_rel_R,
            result.final_cfl,
            result.total_gmres_iters,
            result.total_jvp_evals,
            result.total_pc_rebuilds,
            result.wall_time_s)
    )
    _write_html_report(logger, status)
    if logger.out_cfg.terminal_plot && length(logger.history) >= 2
        _emit_line(logger, "\n" * render_braille_residual_plot(logger.history))
    end
    logger.log_io !== nothing && close(logger.log_io)
    logger.csv_io !== nothing && close(logger.csv_io)
    logger.log_io = nothing
    logger.csv_io = nothing
    return nothing
end

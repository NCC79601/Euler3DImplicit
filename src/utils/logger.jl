"""
    NonlinearHistoryEntry

Per-iteration convergence and memory telemetry recorded by [`ResidualLogger`](@ref) and
returned inside [`NonlinearSolveResult`](@ref).
"""
struct NonlinearHistoryEntry
    iter::Int
    cfl::Float64
    norm_R::Float64
    rel_R::Float64
    eq_norms::SVector{5, Float64}
    eq_rel::SVector{5, Float64}
    α::Float64
    gmres_iters::Int
    jvp_evals::Int
    pc_rebuilt::Bool
    limiter_frozen::Bool
    wall_time_s::Float64
    step_time_s::Float64
    rss_max_mib::Float64
    rss_total_mib::Float64
    heap_total_mib::Float64
end

"""
    NonlinearSolveResult

Summary returned by [`solve_steady!`](@ref).
"""
struct NonlinearSolveResult
    converged::Bool
    n_iters::Int
    final_cfl::Float64
    norm_R0::Float64
    eq_ref_scales::SVector{5, Float64}
    final_norm_R::Float64
    final_rel_R::Float64
    final_eq_norms::SVector{5, Float64}
    total_gmres_iters::Int
    total_jvp_evals::Int
    total_pc_rebuilds::Int
    wall_time_s::Float64
    peak_rss_max_mib::Float64
    peak_rss_total_mib::Float64
    history::Vector{NonlinearHistoryEntry}
    status::Symbol
    termination_reason::String
end

function NonlinearSolveResult(
        converged::Bool,
        n_iters::Int,
        final_cfl::Float64,
        norm_R0::Float64,
        eq_ref_scales::SVector{5, Float64},
        final_norm_R::Float64,
        final_rel_R::Float64,
        final_eq_norms::SVector{5, Float64},
        total_gmres_iters::Int,
        total_jvp_evals::Int,
        total_pc_rebuilds::Int,
        wall_time_s::Float64,
        peak_rss_max_mib::Float64,
        peak_rss_total_mib::Float64,
        history::Vector{NonlinearHistoryEntry}
)
    status = converged ? :converged : :max_iterations
    reason = converged ? "Converged" : "Stopped"
    return NonlinearSolveResult(
        converged,
        n_iters,
        final_cfl,
        norm_R0,
        eq_ref_scales,
        final_norm_R,
        final_rel_R,
        final_eq_norms,
        total_gmres_iters,
        total_jvp_evals,
        total_pc_rebuilds,
        wall_time_s,
        peak_rss_max_mib,
        peak_rss_total_mib,
        history,
        status,
        reason
    )
end

"""
    compute_eq_ref_scales(eq_norms0::SVector{5, Float64}, norm_R0::Float64) -> SVector{5, Float64}

Compute well-scaled per-equation normalization denominators using the vector momentum norm
`||R_mom,0||_2` for `(ρu, ρv, ρw)` and a `1e-2 * ||R_0||_2` floor to avoid artificial
blow-up from near-zero initial components.
"""
function compute_eq_ref_scales(
        eq_norms0::SVector{5, Float64}, norm_R0::Float64
)::SVector{5, Float64}
    mom0 = hypot(eq_norms0[2], eq_norms0[3], eq_norms0[4])
    floor_val = max(1.0e-2 * norm_R0, 1.0e-30)
    return SVector{5, Float64}(
        max(eq_norms0[1], floor_val),
        max(mom0, floor_val),
        max(mom0, floor_val),
        max(mom0, floor_val),
        max(eq_norms0[5], floor_val)
    )
end

"""
    query_memory_mib(comm::MPI.Comm = MPI.COMM_NULL) -> NamedTuple

Query process peak RSS and Julia live heap bytes in MiB, reduced across MPI ranks.
"""
function query_memory_mib(comm::MPI.Comm = MPI.COMM_NULL)
    rss_loc = Float64(Sys.maxrss()) / 1048576.0
    heap_loc = Float64(Base.gc_live_bytes()) / 1048576.0
    if comm == MPI.COMM_NULL
        return (rss_max_mib = rss_loc, rss_total_mib = rss_loc, heap_total_mib = heap_loc)
    end
    rss_max = MPI.Allreduce(rss_loc, max, comm)
    totals = Float64[rss_loc, heap_loc]
    MPI.Allreduce!(totals, +, comm)
    return (rss_max_mib = rss_max, rss_total_mib = totals[1], heap_total_mib = totals[2])
end

"""
    ResidualLogger

Rank-0 convergence logger producing structured terminal/file logs (`solver.log`), full
raw & normalized CSV history (`residuals.csv`), metadata (`run_meta.json`), and terminal
Unicode Braille convergence plots.
"""
mutable struct ResidualLogger
    is_root::Bool
    out_cfg::OutputConfig
    case_name::String
    print_stdout::Bool
    log_io::Union{Nothing, IOStream}
    csv_io::Union{Nothing, IOStream}
    printed_rows::Int
    n_ranks::Int
    n_dofs::Int
    meta_extra::String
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
                "iter,cfl,norm_R,rel_R,norm_rho,norm_rhou,norm_rhov,norm_rhow,norm_rhoE," *
                "rel_rho,rel_rhou,rel_rhov,rel_rhow,rel_rhoE,alpha,gmres_iters,jvp_evals," *
                "pc_rebuilt,limiter_frozen,wall_time_s,step_time_s,rss_max_mib,rss_total_mib,heap_total_mib"
            )
            flush(csv_io)
        end
    end

    ptc_str = string(config_name(typeof(cfg.solver.nonlinear_solver.ptc)))
    lag_str = string(config_name(typeof(cfg.solver.nonlinear_solver.preconditioner_lagging)))
    lim_str = string(config_name(typeof(cfg.physics.limiter)))
    meta_extra = "\"ptc\":\"$ptc_str\",\"lagging\":\"$lag_str\",\"limiter\":\"$lim_str\""

    return ResidualLogger(
        is_root,
        out_cfg,
        cfg.metadata.name,
        print_stdout,
        log_io,
        csv_io,
        0,
        1,
        0,
        meta_extra,
        NonlinearHistoryEntry[]
    )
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

function log_info!(logger::ResidualLogger, msg::AbstractString)
    logger.is_root || return nothing
    if logger.print_stdout
        flush(stdout)
        @info msg
        flush(stderr)
    end
    if logger.log_io !== nothing
        println(logger.log_io, "[Info] ", msg)
        flush(logger.log_io)
    end
    return nothing
end

function log_warn!(logger::ResidualLogger, msg::AbstractString)
    logger.is_root || return nothing
    if logger.print_stdout
        flush(stdout)
        @warn msg
        flush(stderr)
    end
    if logger.log_io !== nothing
        println(logger.log_io, "[Warn] ", msg)
        flush(logger.log_io)
    end
    return nothing
end

const _TABLE_HEADER = " Iter |     CFL    |  ||R||_2   |  Rel ||R|| |  alpha  | GMRES |  JVP  | PC | RSS(MB) |  Time(s) | Step(s)"
const _TABLE_SEP = repeat("-", length(_TABLE_HEADER) + 1)

function _print_table_header!(logger::ResidualLogger)
    _emit_line(logger, _TABLE_SEP)
    _emit_line(logger, _TABLE_HEADER)
    _emit_line(logger, _TABLE_SEP)
    return nothing
end

const _ADJ_TABLE_HEADER = " GMRES |     ||r||_2    |   Rel ||r||  |  PTC |     CFL    |  Time(s)"
const _ADJ_TABLE_SEP = repeat("-", length(_ADJ_TABLE_HEADER) + 1)

function log_adjoint_header!(
        logger::ResidualLogger,
        obj_name::AbstractString,
        obj_idx::Int,
        n_objs::Int
)
    logger.is_root || return nothing
    _emit_line(logger, _ADJ_TABLE_SEP)
    _emit_line(logger, "Adjoint [$(obj_idx)/$(n_objs)]: $(obj_name)")
    _emit_line(logger, _ADJ_TABLE_HEADER)
    _emit_line(logger, _ADJ_TABLE_SEP)
    return nothing
end

function log_adjoint_iter!(
        logger::ResidualLogger,
        iter::Int,
        abs_res::Float64,
        rel_res::Float64,
        wall_s::Float64;
        ptc_step::Int = 0,
        cfl::Float64 = Inf
)
    logger.is_root || return nothing
    cfl_str = isfinite(cfl) ? @sprintf("%10.3e", cfl) : "       Inf"
    msg = @sprintf("%6d | %13.6e | %12.6e | %4d | %s | %8.2f",
        iter, abs_res, rel_res, ptc_step, cfl_str, wall_s)
    _emit_line(logger, msg)
    return nothing
end

function log_adjoint_footer!(logger::ResidualLogger)
    logger.is_root || return nothing
    _emit_line(logger, _ADJ_TABLE_SEP)
    return nothing
end

function _write_run_meta(
        logger::ResidualLogger,
        status::String,
        last_e::Union{Nothing, NonlinearHistoryEntry} = nothing
)
    logger.is_root || return nothing
    isempty(logger.out_cfg.directory) && return nothing
    path = joinpath(logger.out_cfg.directory, "run_meta.json")
    tmp = path * ".tmp"
    iter_v = last_e === nothing ? 0 : last_e.iter
    rel_v = last_e === nothing ? 1.0 : last_e.rel_R
    wall_v = last_e === nothing ? 0.0 : last_e.wall_time_s
    rss_v = last_e === nothing ? 0.0 : last_e.rss_total_mib
    open(tmp, "w") do io
        @printf(io,
            "{\"case_name\":\"%s\",\"status\":\"%s\",\"n_ranks\":%d,\"global_DOFs\":%d,%s,\"iter\":%d,\"rel_R\":%.10e,\"wall_time_s\":%.4f,\"rss_total_mib\":%.2f}\n",
            escape_string(logger.case_name),
            status,
            logger.n_ranks,
            logger.n_dofs,
            logger.meta_extra,
            iter_v,
            rel_v,
            wall_v,
            rss_v)
    end
    mv(tmp, path; force = true)
    return nothing
end

function log_header!(logger::ResidualLogger, n_ranks::Int, n_dofs::Int)
    logger.n_ranks = n_ranks
    logger.n_dofs = n_dofs
    logger.is_root || return nothing
    _emit_line(
        logger,
        @sprintf("Euler3DImplicit Newton-PTC | case=%s | ranks=%d | global_DOFs=%d",
            logger.case_name, n_ranks, n_dofs)
    )
    _print_table_header!(logger)
    _write_run_meta(logger, "Running")
    return nothing
end

function log_step!(
        logger::ResidualLogger,
        entry::NonlinearHistoryEntry;
        force_print::Bool = false
)
    push!(logger.history, entry)
    logger.is_root || return nothing

    if logger.csv_io !== nothing
        @printf(logger.csv_io,
            "%d,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.8e,%d,%d,%d,%d,%.6f,%.6f,%.2f,%.2f,%.2f\n",
            entry.iter,
            entry.cfl,
            entry.norm_R,
            entry.rel_R,
            entry.eq_norms[1],
            entry.eq_norms[2],
            entry.eq_norms[3],
            entry.eq_norms[4],
            entry.eq_norms[5],
            entry.eq_rel[1],
            entry.eq_rel[2],
            entry.eq_rel[3],
            entry.eq_rel[4],
            entry.eq_rel[5],
            entry.α,
            entry.gmres_iters,
            entry.jvp_evals,
            entry.pc_rebuilt ? 1 : 0,
            entry.limiter_frozen ? 1 : 0,
            entry.wall_time_s,
            entry.step_time_s,
            entry.rss_max_mib,
            entry.rss_total_mib,
            entry.heap_total_mib)
        flush(logger.csv_io)
    end

    if force_print || entry.iter == 0 || mod(entry.iter, logger.out_cfg.print_interval) == 0
        hi = logger.out_cfg.header_interval
        if hi > 0 && logger.printed_rows > 0 && mod(logger.printed_rows, hi) == 0
            _print_table_header!(logger)
        end
        pc_flag = entry.pc_rebuilt ? "Y" : "-"
        msg = @sprintf("%5d | %10.3e | %10.3e | %10.3e | %7.4f | %5d | %5d | %2s | %7.1f | %8.2f | %7.2f",
            entry.iter,
            entry.cfl,
            entry.norm_R,
            entry.rel_R,
            entry.α,
            entry.gmres_iters,
            entry.jvp_evals,
            pc_flag,
            entry.rss_total_mib,
            entry.wall_time_s,
            entry.step_time_s)
        _emit_line(logger, msg)
        logger.printed_rows += 1
    end

    if mod(entry.iter, 5) == 0
        _write_run_meta(logger, "Running", entry)
    end
    return nothing
end

function finalize_logger!(logger::ResidualLogger, result::NonlinearSolveResult)
    logger.is_root || return nothing
    status_label, meta_status = if result.status == :converged || result.converged
        "Finished (CONVERGED)", "CONVERGED"
    elseif result.status == :diverged
        "Failed (DIVERGED)", "DIVERGED"
    else
        "Finished (STOPPED - max_iterations)", "STOPPED"
    end

    _emit_line(logger, _TABLE_SEP)
    summary_base = @sprintf("%s: iters=%d, rel_R=%.3e, final_CFL=%.3e, total_GMRES=%d, total_JVP=%d, PC_rebuilds=%d, peak_RSS_total=%.1f MiB (max_rank=%.1f MiB), wall=%.2fs",
        status_label,
        result.n_iters,
        result.final_rel_R,
        result.final_cfl,
        result.total_gmres_iters,
        result.total_jvp_evals,
        result.total_pc_rebuilds,
        result.peak_rss_total_mib,
        result.peak_rss_max_mib,
        result.wall_time_s)
    if result.status == :diverged && !isempty(result.termination_reason)
        _emit_line(logger, summary_base * " | reason=" * result.termination_reason)
        log_warn!(
            logger,
            @sprintf("Solver DIVERGED at iter=%d (rel_R=%.3e, CFL=%.3e): %s",
                result.n_iters, result.final_rel_R, result.final_cfl,
                result.termination_reason)
        )
    else
        _emit_line(logger, summary_base)
        if result.status != :converged && !result.converged
            log_warn!(
                logger,
                @sprintf("Solver reached max_iterations=%d without converging (rel_R=%.3e).",
                    result.n_iters, result.final_rel_R)
            )
        end
    end

    !isempty(logger.history) && _write_run_meta(logger, meta_status, logger.history[end])
    if logger.out_cfg.terminal_plot && length(logger.history) >= 2
        _emit_line(logger, "\n" * render_braille_residual_plot(logger.history))
    end
    # Keep `log_io` open so downstream VTK and adjoint stages append to `solver.log`.
    logger.csv_io !== nothing && close(logger.csv_io)
    logger.csv_io = nothing
    return nothing
end

"""
    close_logger!(logger::ResidualLogger)

Flush and close all remaining file streams (`log_io`, `csv_io`) held by `logger`.
"""
function close_logger!(logger::ResidualLogger)
    logger.log_io !== nothing && close(logger.log_io)
    logger.csv_io !== nothing && close(logger.csv_io)
    logger.log_io = nothing
    logger.csv_io = nothing
    return nothing
end

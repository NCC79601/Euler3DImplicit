function _should_rebuild_preconditioner(
        ::NoLagging,
        ::Int,
        ::Int,
        ::Float64,
        ::Float64,
        ::LinearSolveResult,
        ::Int,
        ::Int,
        ::Bool
)::Bool
    return true
end

function _should_rebuild_preconditioner(
        lag::FixedIntervalLagging,
        iter::Int,
        last_build_iter::Int,
        cfl::Float64,
        last_build_cfl::Float64,
        prev_lin_res::LinearSolveResult,
        ::Int,
        max_lin_iters::Int,
        force_rebuild::Bool
)::Bool
    force_rebuild && return true
    iter <= 1 && return true
    (iter - last_build_iter) >= lag.interval && return true
    (cfl >= 2.0 * last_build_cfl || cfl <= 0.5 * last_build_cfl) && return true
    !prev_lin_res.converged && return true
    prev_lin_res.n_iters >= max(30, div(max_lin_iters, 2)) && return true
    return false
end

function _should_rebuild_preconditioner(
        lag::AdaptiveLagging,
        iter::Int,
        last_build_iter::Int,
        cfl::Float64,
        last_build_cfl::Float64,
        prev_lin_res::LinearSolveResult,
        baseline_gmres_iters::Int,
        ::Int,
        force_rebuild::Bool
)::Bool
    force_rebuild && return true
    iter <= 1 && return true
    (iter - last_build_iter) >= lag.max_interval && return true
    (cfl >= lag.cfl_ratio_threshold * last_build_cfl ||
     cfl <= last_build_cfl / lag.cfl_ratio_threshold) && return true
    !prev_lin_res.converged && return true
    thresh = max(
        lag.gmres_abs_threshold,
        ceil(Int, lag.gmres_ratio_threshold * max(baseline_gmres_iters, 1))
    )
    prev_lin_res.n_iters >= thresh && return true
    return false
end

function _should_rebuild_preconditioner(
        lag::AbstractPreconditionerLagging,
        ::Int,
        ::Int,
        ::Float64,
        ::Float64,
        ::LinearSolveResult,
        ::Int,
        ::Int,
        ::Bool
)::Bool
    error("Preconditioner lagging strategy $(typeof(lag)) is not implemented yet.")
end

function _nonlinear_converged(
        crit::ConstRelativeResidualDrop,
        norm_R::Float64,
        norm_R0::Float64
)::Bool
    return norm_R / max(norm_R0, 1.0e-30) <= crit.value
end

function _nonlinear_converged(
        crit::AbstractConvergenceCriterion,
        ::Float64,
        ::Float64
)::Bool
    error("Nonlinear convergence criterion $(typeof(crit)) is not implemented yet.")
end

"""
    solve_steady!(
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, ResidualLogger} = nothing,
        max_cfl_retries::Int = 8,
    ) -> NonlinearSolveResult

Run the steady-state JFNK Newton-PTC solver on initialized conservative state `U` using
pseudo-transient continuation, lagged/adaptive 1st-order `BlockILU0` preconditioning,
matrix-free `Enzyme` JVP Krylov GMRES, and Zhang-Hager non-monotone + Kelley globalization.
"""
function solve_steady!(
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, ResidualLogger} = nothing,
        monitor_manager::Union{Nothing, MonitorManager} = nothing,
        max_cfl_retries::Int = 8,
        divergence_ratio::Float64 = 1.0e3
)::NonlinearSolveResult where {T <: AbstractFloat}
    t_start = time()
    n_owned = disc.n_owned
    nonlin = cfg.solver.nonlinear_solver
    lin_cfg = cfg.solver.linear_solver
    ptc = nonlin.ptc
    ls_cfg = nonlin.line_search
    freeze_cfg = nonlin.limiter_freezing
    startup_cfg = nonlin.first_order_startup

    R = zeros(T, 5, n_owned)
    R_try = zeros(T, 5, n_owned)
    U_try = copy(U)
    ΔU = zeros(T, 5, n_owned)
    Δτ = Vector{T}(undef, n_owned)

    logger !== nothing &&
        log_info!(logger, "Evaluating initial residual & allocating Jacobian / GMRES workspaces...")

    halo_exchange!(U, disc.halo_plan, comm)
    compute_residual!(
        R, U, disc, ws, comm; freeze_limiter = false, order = disc.accuracy_order
    )
    norm_R_final0, eq_norms_final0 = compute_residual_norms(R, n_owned, comm)
    norm_R0_final = max(norm_R_final0, 1.0e-30)
    eq_ref_final = compute_eq_ref_scales(eq_norms_final0, norm_R0_final)

    in_startup = startup_cfg.enabled && disc.accuracy_order == 2 &&
                 startup_cfg.max_iterations > 0
    current_order = in_startup ? 1 : disc.accuracy_order

    if in_startup
        compute_residual!(R, U, disc, ws, comm; freeze_limiter = false, order = 1)
        norm_R, eq_norms = compute_residual_norms(R, n_owned, comm)
        norm_R0 = max(norm_R, 1.0e-30)
        eq_ref = compute_eq_ref_scales(eq_norms, norm_R0)
        logger !== nothing && log_info!(
            logger,
            @sprintf("Starting 1st-order warm-start (max_iters=%d, rel_tol=%.2e, max_CFL=%.1f).",
                startup_cfg.max_iterations, startup_cfg.residual_threshold,
                startup_cfg.cfl_max)
        )
    else
        norm_R = norm_R_final0
        eq_norms = eq_norms_final0
        norm_R0 = norm_R0_final
        eq_ref = eq_ref_final
    end

    M = build_block_csr_pattern(disc.topo, n_owned)
    ilu = BlockILU0Preconditioner(M)
    op = JFNKLinearOperator(
        U,
        Δτ,
        disc,
        ws;
        prec = ilu,
        comm = comm,
        order = current_order,
        include_time_term = true,
        exchange_halo = true,
        freeze_limiter = false
    )
    lin_ws = lin_cfg.backend isa JuliaNativeBackend ? KrylovGmresWorkspace(op, lin_cfg) :
             nothing

    cfl = in_startup ? min(initial_cfl(ptc), startup_cfg.cfl_max) : initial_cfl(ptc)
    last_build_iter = 0
    last_build_cfl = cfl
    baseline_gmres = 0
    prev_lin_res = LinearSolveResult(true, 0, 0.0, 0.0, 0)
    norm_R_prev = norm_R
    η_prev = 0.0
    α_prev = ls_cfg.α_init
    force_rebuild = true
    limiter_frozen = false

    nm_win = ls_cfg isa BacktrackingLineSearchConfig ? ls_cfg.nonmonotone_window : 1
    η_zh = nm_win <= 1 ? 0.0 : Float64(nm_win - 1) / Float64(nm_win)
    zh_Q = 1.0
    zh_C = norm_R

    total_gmres = 0
    total_jvp = 0
    total_pc = 0
    n_iters = 0
    converged = !in_startup &&
                _nonlinear_converged(nonlin.convergence_criteria, norm_R, norm_R0_final)
    status = converged ? :converged : :max_iterations
    termination_reason = converged ? "Converged" :
                         "Reached max_iterations without meeting convergence tolerance"

    n_ranks = comm == MPI.COMM_NULL ? 1 : MPI.Comm_size(comm)
    n_dofs_glob = comm == MPI.COMM_NULL ? n_owned : MPI.Allreduce(n_owned, +, comm)
    history = NonlinearHistoryEntry[]

    mem0 = query_memory_mib(comm)
    peak_rss_max = mem0.rss_max_mib
    peak_rss_total = mem0.rss_total_mib

    logger !== nothing &&
        log_info!(logger, "Entering Newton-PTC loop (step 1 includes first-run Enzyme AD compilation)...")
    logger !== nothing && log_header!(logger, n_ranks, n_dofs_glob)
    e0 = NonlinearHistoryEntry(
        0,
        cfl,
        norm_R,
        norm_R / norm_R0,
        eq_norms,
        eq_norms ./ eq_ref,
        0.0,
        0,
        0,
        false,
        false,
        time() - t_start,
        0.0,
        mem0.rss_max_mib,
        mem0.rss_total_mib,
        mem0.heap_total_mib
    )
    push!(history, e0)
    logger !== nothing && log_step!(logger, e0; force_print = true)
    monitor_manager !== nothing &&
        record_monitors!(monitor_manager, 0, U, disc, comm; force = true)

    for iter in 1:(nonlin.max_iterations)
        converged && break
        n_iters = iter
        t_iter_start = time()

        if !in_startup && freeze_cfg.enabled && !limiter_frozen &&
           disc.accuracy_order == 2 &&
           iter >= freeze_cfg.min_iterations &&
           (norm_R / norm_R0) <= freeze_cfg.residual_threshold
            compute_residual!(R, U, disc, ws, comm; freeze_limiter = false, order = 2)
            limiter_frozen = true
            op.freeze_limiter[] = true
            force_rebuild = true
            logger !== nothing && log_info!(
                logger,
                @sprintf("Limiter frozen at iter=%d (rel_R=%.3e <= %.3e).",
                    iter, norm_R / norm_R0, freeze_cfg.residual_threshold)
            )
        end

        accepted = false
        ls_res = LineSearchResult(false, 0.0, 0, norm_R, eq_norms, false)
        lin_res = prev_lin_res
        pc_rebuilt_any = false
        cfl_used = cfl
        norm_R_ref = zh_C

        for _ in 0:max_cfl_retries
            cfl_used = cfl
            compute_local_timestep!(Δτ, U, disc, T(cfl))
            rebuild = _should_rebuild_preconditioner(
                nonlin.preconditioner_lagging,
                iter,
                last_build_iter,
                cfl,
                last_build_cfl,
                prev_lin_res,
                baseline_gmres,
                lin_cfg.max_iterations,
                force_rebuild
            )
            if rebuild
                assemble_jacobian_1st!(M, U, Δτ, disc, comm; include_time_term = true)
                factorize!(ilu, M)
                last_build_iter = iter
                last_build_cfl = cfl
                total_pc += 1
                pc_rebuilt_any = true
                force_rebuild = false
            end

            η_k = compute_forcing_term(
                lin_cfg.convergence_criteria,
                norm_R,
                norm_R_prev,
                η_prev;
                α_prev = α_prev
            )
            lin_res = solve_linear_system!(ΔU, op, R, cfg; rtol = η_k, lin_ws = lin_ws)
            total_gmres += lin_res.n_iters
            total_jvp += lin_res.matvec_evals
            if rebuild
                baseline_gmres = lin_res.n_iters
            end

            ls_res = line_search!(
                U_try,
                R_try,
                U,
                ΔU,
                disc,
                ws,
                norm_R,
                norm_R_ref,
                cfl,
                ls_cfg,
                comm;
                freeze_limiter = limiter_frozen,
                order = current_order
            )
            if ls_res.accepted
                accepted = true
                η_prev = η_k
                break
            end

            cfl = shrink_cfl(ptc, cfl)
            force_rebuild = true
        end

        if !accepted
            status = :diverged
            termination_reason = @sprintf("Line search failed after exhausting %d CFL retries (CFL=%.3e)",
                max_cfl_retries,
                cfl)
            break
        end

        @inbounds for i in 1:n_owned
            for q in 1:5
                U[q, i] = U_try[q, i]
            end
        end
        halo_exchange!(U, disc.halo_plan, comm)
        copyto!(R, R_try)

        norm_R_prev = norm_R
        norm_R = ls_res.norm_R
        eq_norms = ls_res.eq_norms
        α_prev = ls_res.α
        prev_lin_res = lin_res

        zh_Q_new = η_zh * zh_Q + 1.0
        zh_C = (η_zh * zh_Q * zh_C + norm_R) / zh_Q_new
        zh_Q = zh_Q_new

        mem = query_memory_mib(comm)
        peak_rss_max = max(peak_rss_max, mem.rss_max_mib)
        peak_rss_total = max(peak_rss_total, mem.rss_total_mib)

        entry = NonlinearHistoryEntry(
            iter,
            cfl_used,
            norm_R,
            norm_R / norm_R0,
            eq_norms,
            eq_norms ./ eq_ref,
            ls_res.α,
            lin_res.n_iters,
            lin_res.matvec_evals,
            pc_rebuilt_any,
            limiter_frozen,
            time() - t_start,
            time() - t_iter_start,
            mem.rss_max_mib,
            mem.rss_total_mib,
            mem.heap_total_mib
        )
        push!(history, entry)

        if in_startup && (iter >= startup_cfg.max_iterations ||
            (norm_R / norm_R0) <= startup_cfg.residual_threshold)
            logger !== nothing && log_step!(logger, entry; force_print = true)
            if !isfinite(norm_R)
                status = :diverged
                termination_reason = "Non-finite residual norm (NaN/Inf)"
                break
            end
            in_startup = false
            current_order = 2
            op.order[] = 2
            compute_residual!(R, U, disc, ws, comm; freeze_limiter = false, order = 2)
            norm_R, eq_norms = compute_residual_norms(R, n_owned, comm)
            norm_R0 = norm_R0_final
            eq_ref = eq_ref_final
            norm_R_prev = norm_R
            zh_Q = 1.0
            zh_C = norm_R
            η_prev = 0.0
            α_prev = ls_cfg.α_init
            cfl = clamp(startup_cfg.cfl_after_switch, ptc.cfl_min, ptc.cfl_max)
            force_rebuild = true
            if !isfinite(norm_R)
                status = :diverged
                termination_reason = "Non-finite 2nd-order residual norm after warm-start switch"
                break
            elseif norm_R / norm_R0 > divergence_ratio
                status = :diverged
                termination_reason = @sprintf("Relative residual exceeded divergence threshold after switch (%.3e > %.1e)",
                    norm_R / norm_R0,
                    divergence_ratio)
                break
            end
            converged = _nonlinear_converged(nonlin.convergence_criteria, norm_R, norm_R0)
            logger !== nothing && log_info!(
                logger,
                @sprintf("Switched to 2nd-order at iter=%d (rel_R_2nd=%.3e, reset CFL=%.2e).",
                    iter, norm_R / norm_R0, cfl)
            )
        else
            rel_curr = norm_R / norm_R0
            if !isfinite(norm_R)
                logger !== nothing && log_step!(logger, entry; force_print = true)
                status = :diverged
                termination_reason = "Non-finite residual norm (NaN/Inf)"
                break
            elseif rel_curr > divergence_ratio
                logger !== nothing && log_step!(logger, entry; force_print = true)
                status = :diverged
                termination_reason = @sprintf("Relative residual exceeded divergence threshold (%.3e > %.1e)",
                    rel_curr,
                    divergence_ratio)
                break
            end
            converged = !in_startup &&
                        _nonlinear_converged(nonlin.convergence_criteria, norm_R, norm_R0)
            logger !== nothing && log_step!(
                logger,
                entry;
                force_print = converged || iter == nonlin.max_iterations
            )
            if !converged
                next_cfl = lin_res.converged ?
                           update_cfl(
                    ptc, cfl_used, norm_R, norm_R_prev;
                    α = ls_res.α, α_init = ls_cfg.α_init
                ) :
                           shrink_cfl(ptc, cfl_used)
                cfl = in_startup ? min(next_cfl, startup_cfg.cfl_max) : next_cfl
                if ls_res.α < 0.5 * ls_cfg.α_init
                    force_rebuild = true
                end
            end
        end

        monitor_manager !== nothing &&
            record_monitors!(monitor_manager, iter, U, disc, comm; force = converged)
    end

    monitor_manager !== nothing &&
        record_monitors!(monitor_manager, n_iters, U, disc, comm; force = true)

    if converged
        status = :converged
        termination_reason = "Converged"
    elseif status != :diverged
        rel_end = norm_R / norm_R0
        if !isfinite(norm_R) || rel_end > 10.0
            status = :diverged
            termination_reason = !isfinite(norm_R) ?
                                 "Non-finite residual norm (NaN/Inf)" :
                                 @sprintf("Residual grew >10x initial norm without converging (rel_R=%.3e)",
                rel_end)
        else
            status = :max_iterations
            termination_reason = "Reached max_iterations without meeting convergence tolerance"
        end
    end

    result = NonlinearSolveResult(
        converged,
        n_iters,
        cfl,
        norm_R0,
        eq_ref,
        norm_R,
        norm_R / norm_R0,
        eq_norms,
        total_gmres,
        total_jvp,
        total_pc,
        time() - t_start,
        peak_rss_max,
        peak_rss_total,
        history,
        status,
        termination_reason
    )
    logger !== nothing && finalize_logger!(logger, result)
    return result
end

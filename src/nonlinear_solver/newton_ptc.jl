@inline function _nonlinear_abs_tol(
        crit::ConstRelativeResidualDrop, norm_R0::Float64
)::Float64
    return crit.value * norm_R0
end

@inline function _nonlinear_abs_tol(::AbstractConvergenceCriterion, ::Float64)::Float64
    return 0.0
end

mutable struct _NewtonPTCState
    in_startup::Bool
    current_order::Int
    limiter_frozen::Bool
    cfl::Float64
    norm_R::Float64
    norm_R_prev::Float64
    norm_R0::Float64
    norm_R0_final::Float64
    eq_norms::SVector{5, Float64}
    eq_ref::SVector{5, Float64}
    eq_ref_final::SVector{5, Float64}
    η_prev::Float64
    last_build_iter::Int
    last_build_cfl::Float64
    baseline_gmres::Int
    prev_lin_res::LinearSolveResult
    force_rebuild::Bool
    total_gmres::Int
    total_jvp::Int
    total_pc::Int
    n_iters::Int
    converged::Bool
    status::Symbol
    termination_reason::String
    peak_rss_max::Float64
    peak_rss_total::Float64
end

function _maybe_freeze_limiter!(
        st::_NewtonPTCState,
        iter::Int,
        R::Matrix{T},
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        op::JFNKLinearOperator{T},
        freeze_cfg::LimiterFreezingConfig,
        comm::MPI.Comm,
        logger::Union{Nothing, SolverLogger}
) where {T}
    if !st.in_startup && freeze_cfg.enabled && !st.limiter_frozen &&
       disc.accuracy_order == 2 &&
       iter >= freeze_cfg.min_iterations &&
       (st.norm_R / st.norm_R0) <= freeze_cfg.residual_threshold
        compute_residual!(R, U, disc, ws, comm; freeze_limiter = false, order = 2)
        st.limiter_frozen = true
        op.freeze_limiter[] = true
        st.force_rebuild = true
        logger !== nothing && log_info!(
            logger,
            @sprintf("Limiter frozen at iter=%d (rel_R=%.3e <= %.3e).",
                iter, st.norm_R / st.norm_R0, freeze_cfg.residual_threshold)
        )
    end
    return nothing
end

function _attempt_ptc_step!(
        st::_NewtonPTCState,
        iter::Int,
        U::Matrix{T},
        R::Matrix{T},
        U_try::Matrix{T},
        R_try::Matrix{T},
        ΔU::Matrix{T},
        Δτ::Vector{T},
        M::BlockCSRMatrix{T},
        ilu::BlockILU0Preconditioner{T},
        op::JFNKLinearOperator{T},
        lin_ws,
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        cfg::SimulationConfig,
        comm::MPI.Comm,
        max_cfl_retries::Int
) where {T}
    nonlin = cfg.solver.nonlinear_solver
    lin_cfg = cfg.solver.linear_solver
    ptc = nonlin.ptc
    ls_cfg = nonlin.line_search
    startup_cfg = nonlin.first_order_startup

    nl_abs_tol = st.in_startup ?
                 startup_cfg.residual_threshold * st.norm_R0 :
                 _nonlinear_abs_tol(nonlin.convergence_criteria, st.norm_R0)

    accepted = false
    ls_res = LineSearchResult(false, 0.0, 0, st.norm_R, st.eq_norms)
    lin_res = st.prev_lin_res
    pc_rebuilt_any = false
    cfl_used = st.cfl

    for _ in 0:max_cfl_retries
        cfl_used = st.cfl
        compute_local_timestep!(Δτ, U, disc, T(st.cfl))
        rebuild = _should_rebuild_preconditioner(
            nonlin.preconditioner_lagging,
            iter,
            st.last_build_iter,
            st.cfl,
            st.last_build_cfl,
            st.prev_lin_res,
            st.baseline_gmres,
            st.force_rebuild
        )
        if rebuild
            assemble_jacobian_1st!(M, U, Δτ, disc, comm; include_time_term = true)
            factorize!(ilu, M)
            st.last_build_iter = iter
            st.last_build_cfl = st.cfl
            st.total_pc += 1
            pc_rebuilt_any = true
            st.force_rebuild = false
        end

        η_k = compute_forcing_term(
            lin_cfg.convergence_criteria,
            st.norm_R,
            st.norm_R_prev,
            st.η_prev;
            nl_abs_tol = nl_abs_tol
        )
        lin_res = solve_linear_system!(ΔU, op, R, cfg; rtol = η_k, lin_ws = lin_ws)
        st.total_gmres += lin_res.n_iters
        st.total_jvp += lin_res.matvec_evals
        if rebuild
            st.baseline_gmres = lin_res.n_iters
        end

        ls_res = line_search!(
            U_try,
            R_try,
            U,
            ΔU,
            Δτ,
            disc,
            ws,
            st.norm_R,
            ls_cfg,
            comm;
            freeze_limiter = st.limiter_frozen,
            order = st.current_order
        )
        if ls_res.accepted
            accepted = true
            st.η_prev = η_k
            break
        end

        st.cfl = shrink_cfl(ptc, st.cfl)
        st.force_rebuild = true
    end

    return (
        accepted = accepted,
        ls_res = ls_res,
        lin_res = lin_res,
        pc_rebuilt = pc_rebuilt_any,
        cfl_used = cfl_used
    )
end

function _switch_to_second_order!(
        st::_NewtonPTCState,
        iter::Int,
        R::Matrix{T},
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        op::JFNKLinearOperator{T},
        nonlin::NonlinearSolverConfig,
        divergence_ratio::Float64,
        comm::MPI.Comm,
        logger::Union{Nothing, SolverLogger}
)::Bool where {T}
    if !isfinite(st.norm_R)
        st.status = :diverged
        st.termination_reason = "Non-finite residual norm (NaN/Inf)"
        return false
    end
    st.in_startup = false
    st.current_order = 2
    op.order[] = 2
    compute_residual!(R, U, disc, ws, comm; freeze_limiter = false, order = 2)
    st.norm_R, st.eq_norms = compute_residual_norms(R, disc.n_owned, comm)
    st.norm_R0 = st.norm_R0_final
    st.eq_ref = st.eq_ref_final
    st.norm_R_prev = st.norm_R
    st.η_prev = 0.0
    st.cfl = clamp(
        nonlin.first_order_startup.cfl_after_switch,
        nonlin.ptc.cfl_min,
        nonlin.ptc.cfl_max
    )
    st.force_rebuild = true

    if !isfinite(st.norm_R)
        st.status = :diverged
        st.termination_reason = "Non-finite 2nd-order residual norm after warm-start switch"
        return false
    elseif st.norm_R / st.norm_R0 > divergence_ratio
        st.status = :diverged
        st.termination_reason = @sprintf("Relative residual exceeded divergence threshold after switch (%.3e > %.1e)",
            st.norm_R / st.norm_R0, divergence_ratio)
        return false
    end

    st.converged = _nonlinear_converged(nonlin.convergence_criteria, st.norm_R, st.norm_R0)
    logger !== nothing && log_info!(
        logger,
        @sprintf("Switched to 2nd-order at iter=%d (rel_R_2nd=%.3e, reset CFL=%.2e).",
            iter, st.norm_R / st.norm_R0, st.cfl)
    )
    return true
end

function _finalize_steady_result(
        st::_NewtonPTCState,
        history::Vector{NonlinearHistoryEntry},
        t_start::Float64,
        cfg::SimulationConfig,
        logger::Union{Nothing, SolverLogger},
        monitor_manager::Union{Nothing, MonitorManager}
)::NonlinearSolveResult
    if st.converged
        st.status = :converged
        st.termination_reason = "Converged"
    elseif st.status != :diverged
        if !isfinite(st.norm_R)
            st.status = :diverged
            st.termination_reason = "Non-finite residual norm (NaN/Inf)"
        else
            st.status = :max_iterations
            st.termination_reason = "Reached max_iterations without meeting convergence tolerance"
        end
    end

    result = NonlinearSolveResult(;
        converged = st.converged,
        n_iters = st.n_iters,
        final_cfl = st.cfl,
        norm_R0 = st.norm_R0,
        eq_ref_scales = st.eq_ref,
        final_norm_R = st.norm_R,
        final_rel_R = st.norm_R / st.norm_R0,
        final_eq_norms = st.eq_norms,
        total_gmres_iters = st.total_gmres,
        total_jvp_evals = st.total_jvp,
        total_pc_rebuilds = st.total_pc,
        wall_time_s = time() - t_start,
        peak_rss_max_mib = st.peak_rss_max,
        peak_rss_total_mib = st.peak_rss_total,
        history = history,
        status = st.status,
        termination_reason = st.termination_reason,
        limiter_frozen = st.limiter_frozen
    )
    meta_status = st.status == :converged ? "CONVERGED" :
                  (st.status == :diverged ? "DIVERGED" : "STOPPED")
    monitor_manager !== nothing &&
        write_monitor_summary!(monitor_manager, cfg.metadata.name, meta_status)
    logger !== nothing && finalize_logger!(logger, result)
    return result
end

"""
    solve_steady!(
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, SolverLogger} = nothing,
        monitor_manager::Union{Nothing, MonitorManager} = nothing,
        max_cfl_retries::Int = 8,
        divergence_ratio::Float64 = 1.0e3,
    ) -> NonlinearSolveResult

Run the steady-state JFNK Newton-PTC solver on initialized conservative state `U` using
pseudo-transient continuation, lagged/adaptive 1st-order `BlockILU0` preconditioning,
matrix-free `Enzyme` JVP Krylov GMRES/BiCGSTAB, and monotone PTC-residual Armijo
backtracking with analytical positivity limiting and polynomial step prediction.
"""
function solve_steady!(
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, SolverLogger} = nothing,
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
        norm_R, eq_norms = norm_R_final0, eq_norms_final0
        norm_R0, eq_ref = norm_R0_final, eq_ref_final
    end

    M = build_block_csr_pattern(disc.topo, n_owned)
    ilu = BlockILU0Preconditioner(M)
    op = JFNKLinearOperator(
        U, Δτ, disc, ws;
        prec = ilu, comm = comm,
        order = in_startup ? 1 : disc.accuracy_order,
        include_time_term = true, exchange_halo = true, freeze_limiter = false
    )
    lin_ws = if lin_cfg.backend isa JuliaNativeBackend
        uppercase(lin_cfg.solver) == "BICGSTAB" ? KrylovBicgstabWorkspace(op) :
        KrylovGmresWorkspace(op, lin_cfg)
    else
        nothing
    end

    cfl0 = in_startup ? min(initial_cfl(ptc), startup_cfg.cfl_max) : initial_cfl(ptc)
    conv0 = !in_startup &&
            _nonlinear_converged(nonlin.convergence_criteria, norm_R, norm_R0_final)
    mem0 = query_memory_mib(comm)
    st = _NewtonPTCState(
        in_startup,
        in_startup ? 1 : disc.accuracy_order,
        false,
        cfl0,
        norm_R,
        norm_R,
        norm_R0,
        norm_R0_final,
        eq_norms,
        eq_ref,
        eq_ref_final,
        0.0,
        0,
        cfl0,
        0,
        LinearSolveResult(true, 0, 0.0, 0.0, 0),
        true,
        0,
        0,
        0,
        0,
        conv0,
        conv0 ? :converged : :max_iterations,
        conv0 ? "Converged" :
        "Reached max_iterations without meeting convergence tolerance",
        mem0.rss_max_mib,
        mem0.rss_total_mib
    )

    n_ranks = comm == MPI.COMM_NULL ? 1 : MPI.Comm_size(comm)
    n_dofs_glob = comm == MPI.COMM_NULL ? n_owned : MPI.Allreduce(n_owned, +, comm)
    history = NonlinearHistoryEntry[]

    logger !== nothing &&
        log_info!(logger, "Entering Newton-PTC loop (step 1 includes first-run Enzyme AD compilation)...")
    logger !== nothing && log_header!(logger, n_ranks, n_dofs_glob)
    e0 = NonlinearHistoryEntry(;
        iter = 0, cfl = st.cfl, norm_R = st.norm_R, rel_R = st.norm_R / st.norm_R0,
        eq_norms = st.eq_norms, eq_rel = st.eq_norms ./ st.eq_ref,
        wall_time_s = time() - t_start,
        rss_max_mib = mem0.rss_max_mib, rss_total_mib = mem0.rss_total_mib,
        heap_total_mib = mem0.heap_total_mib
    )
    push!(history, e0)
    logger !== nothing && log_step!(logger, e0; force_print = true)
    monitor_manager !== nothing &&
        record_monitors!(monitor_manager, 0, U, disc, comm; force = true)

    for iter in 1:(nonlin.max_iterations)
        st.converged && break
        st.n_iters = iter
        t_iter_start = time()

        _maybe_freeze_limiter!(
            st, iter, R, U, disc, ws, op, nonlin.limiter_freezing, comm, logger
        )
        step = _attempt_ptc_step!(
            st, iter, U, R, U_try, R_try, ΔU, Δτ, M, ilu, op, lin_ws,
            disc, ws, cfg, comm, max_cfl_retries
        )
        if !step.accepted
            st.status = :diverged
            st.termination_reason = @sprintf("Line search failed after exhausting %d CFL retries (CFL=%.3e)",
                max_cfl_retries, st.cfl)
            break
        end

        @inbounds for i in 1:n_owned, q in 1:5

            U[q, i] = U_try[q, i]
        end
        halo_exchange!(U, disc.halo_plan, comm)
        copyto!(R, R_try)

        st.norm_R_prev = st.norm_R
        st.norm_R = step.ls_res.norm_R
        st.eq_norms = step.ls_res.eq_norms
        st.prev_lin_res = step.lin_res

        mem = query_memory_mib(comm)
        st.peak_rss_max = max(st.peak_rss_max, mem.rss_max_mib)
        st.peak_rss_total = max(st.peak_rss_total, mem.rss_total_mib)

        entry = NonlinearHistoryEntry(;
            iter = iter, cfl = step.cfl_used, norm_R = st.norm_R,
            rel_R = st.norm_R / st.norm_R0, eq_norms = st.eq_norms,
            eq_rel = st.eq_norms ./ st.eq_ref, α = step.ls_res.α,
            gmres_iters = step.lin_res.n_iters, jvp_evals = step.lin_res.matvec_evals,
            pc_rebuilt = step.pc_rebuilt, limiter_frozen = st.limiter_frozen,
            wall_time_s = time() - t_start, step_time_s = time() - t_iter_start,
            rss_max_mib = mem.rss_max_mib, rss_total_mib = mem.rss_total_mib,
            heap_total_mib = mem.heap_total_mib
        )
        push!(history, entry)

        if st.in_startup && (iter >= startup_cfg.max_iterations ||
            (st.norm_R / st.norm_R0) <= startup_cfg.residual_threshold)
            logger !== nothing && log_step!(logger, entry; force_print = true)
            _switch_to_second_order!(
                st, iter, R, U, disc, ws, op, nonlin, divergence_ratio, comm, logger
            ) || break
        else
            rel_curr = st.norm_R / st.norm_R0
            if !isfinite(st.norm_R)
                logger !== nothing && log_step!(logger, entry; force_print = true)
                st.status = :diverged
                st.termination_reason = "Non-finite residual norm (NaN/Inf)"
                break
            elseif rel_curr > divergence_ratio
                logger !== nothing && log_step!(logger, entry; force_print = true)
                st.status = :diverged
                st.termination_reason = @sprintf("Relative residual exceeded divergence threshold (%.3e > %.1e)",
                    rel_curr, divergence_ratio)
                break
            end
            st.converged = !st.in_startup &&
                           _nonlinear_converged(
                nonlin.convergence_criteria, st.norm_R, st.norm_R0
            )
            logger !== nothing && log_step!(
                logger, entry;
                force_print = st.converged || iter == nonlin.max_iterations
            )
            if !st.converged
                next_cfl = step.lin_res.converged ?
                           update_cfl(
                    ptc, step.cfl_used, st.norm_R, st.norm_R_prev;
                    α = step.ls_res.α, α_init = ls_cfg.α_init
                ) :
                           shrink_cfl(ptc, step.cfl_used)
                st.cfl = st.in_startup ? min(next_cfl, startup_cfg.cfl_max) : next_cfl
                if step.ls_res.α < 0.25 * ls_cfg.α_init
                    st.force_rebuild = true
                end
            end
        end

        monitor_manager !== nothing &&
            record_monitors!(monitor_manager, iter, U, disc, comm; force = st.converged)
    end

    monitor_manager !== nothing &&
        record_monitors!(monitor_manager, st.n_iters, U, disc, comm; force = true)

    return _finalize_steady_result(st, history, t_start, cfg, logger, monitor_manager)
end

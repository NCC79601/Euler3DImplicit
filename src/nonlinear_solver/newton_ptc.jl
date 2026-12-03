function _should_rebuild_preconditioner(
        ::NoLagging,
        ::Int,
        ::Int,
        ::Float64,
        ::Float64,
        ::LinearSolveResult,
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
        lag::AbstractPreconditionerLagging,
        ::Int,
        ::Int,
        ::Float64,
        ::Float64,
        ::LinearSolveResult,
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
pseudo-transient continuation, lagged 1st-order `BlockILU0` preconditioning, matrix-free
`Enzyme` JVP Krylov GMRES, and positivity-preserving globalization.
"""
function solve_steady!(
        U::Matrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        logger::Union{Nothing, ResidualLogger} = nothing,
        max_cfl_retries::Int = 8
)::NonlinearSolveResult where {T <: AbstractFloat}
    t_start = time()
    n_owned = disc.n_owned
    n_local = disc.n_local
    nonlin = cfg.solver.nonlinear_solver
    lin_cfg = cfg.solver.linear_solver
    ptc = nonlin.ptc

    R = zeros(T, 5, n_owned)
    R_try = zeros(T, 5, n_owned)
    U_try = copy(U)
    ΔU = zeros(T, 5, n_owned)
    Δτ = Vector{T}(undef, n_owned)

    halo_exchange!(U, disc.halo_plan, comm)
    compute_residual!(R, U, disc, ws, comm)
    norm_R, eq_norms = compute_residual_norms(R, n_owned, comm)
    norm_R0 = max(norm_R, 1.0e-30)

    M = build_block_csr_pattern(disc.topo, n_owned)
    ilu = BlockILU0Preconditioner(M)
    op = JFNKLinearOperator(
        U,
        Δτ,
        disc,
        ws;
        prec = ilu,
        comm = comm,
        order = disc.accuracy_order,
        include_time_term = true,
        exchange_halo = true
    )

    cfl = initial_cfl(ptc)
    last_build_iter = 0
    last_build_cfl = cfl
    prev_lin_res = LinearSolveResult(true, 0, 0.0, 0.0, 0)
    norm_R_prev = norm_R
    η_prev = 0.0
    force_rebuild = true

    total_gmres = 0
    total_jvp = 0
    total_pc = 0
    n_iters = 0
    converged = _nonlinear_converged(nonlin.convergence_criteria, norm_R, norm_R0)

    n_ranks = comm == MPI.COMM_NULL ? 1 : MPI.Comm_size(comm)
    n_dofs_glob = comm == MPI.COMM_NULL ? n_owned : MPI.Allreduce(n_owned, +, comm)
    history = NonlinearHistoryEntry[]

    logger !== nothing && log_header!(logger, n_ranks, n_dofs_glob)
    e0 = NonlinearHistoryEntry(
        0,
        cfl,
        norm_R,
        norm_R / norm_R0,
        eq_norms,
        0.0,
        0,
        0,
        false,
        time() - t_start
    )
    push!(history, e0)
    logger !== nothing && log_step!(logger, e0; force_print = true)

    for iter in 1:(nonlin.max_iterations)
        converged && break
        n_iters = iter

        accepted = false
        ls_res = LineSearchResult(false, 0.0, 0, norm_R, eq_norms, false)
        lin_res = prev_lin_res
        pc_rebuilt_any = false
        cfl_used = cfl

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
                η_prev
            )
            lin_res = solve_linear_system!(ΔU, op, R, cfg; rtol = η_k)
            total_gmres += lin_res.n_iters
            total_jvp += lin_res.jvp_evals

            ls_res = line_search!(
                U_try,
                R_try,
                U,
                ΔU,
                disc,
                ws,
                norm_R,
                cfl,
                iter,
                nonlin.line_search,
                comm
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
        prev_lin_res = lin_res
        converged = _nonlinear_converged(nonlin.convergence_criteria, norm_R, norm_R0)

        entry = NonlinearHistoryEntry(
            iter,
            cfl_used,
            norm_R,
            norm_R / norm_R0,
            eq_norms,
            ls_res.α,
            lin_res.n_iters,
            lin_res.jvp_evals,
            pc_rebuilt_any,
            time() - t_start
        )
        push!(history, entry)
        logger !== nothing && log_step!(
            logger,
            entry;
            force_print = converged || iter == nonlin.max_iterations
        )

        if !converged
            cfl = lin_res.converged ?
                  update_cfl(ptc, cfl_used, norm_R, norm_R_prev) :
                  shrink_cfl(ptc, cfl_used)
        end
    end

    result = NonlinearSolveResult(
        converged,
        n_iters,
        cfl,
        norm_R0,
        norm_R,
        norm_R / norm_R0,
        eq_norms,
        total_gmres,
        total_jvp,
        total_pc,
        time() - t_start,
        history
    )
    logger !== nothing && finalize_logger!(logger, result)
    return result
end

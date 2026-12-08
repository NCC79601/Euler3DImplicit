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

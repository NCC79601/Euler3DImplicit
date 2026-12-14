"""
    NonlinearHistoryEntry

Per-iteration convergence and memory telemetry recorded by [`SolverLogger`](@ref) and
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
    limiter_frozen::Bool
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
        history::Vector{NonlinearHistoryEntry},
        status::Symbol,
        termination_reason::String
)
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
        termination_reason,
        false
    )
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
        reason,
        false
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
    LineSearchResult

Outcome returned by [`line_search!`](@ref), recording step acceptance, step size `α`,
residual evaluations performed, final steady residual norm, per-equation norms, and whether
a polynomial (2-point quadratic or 3-point cubic) backtracking step was proposed.
"""
struct LineSearchResult
    accepted::Bool
    α::Float64
    n_evals::Int
    norm_R::Float64
    eq_norms::SVector{5, Float64}
    used_quadratic::Bool
end

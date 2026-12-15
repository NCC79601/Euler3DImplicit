"""
    NonlinearHistoryEntry

Per-iteration convergence and memory telemetry recorded by [`SolverLogger`](@ref) and
returned inside [`NonlinearSolveResult`](@ref).
"""
Base.@kwdef struct NonlinearHistoryEntry
    iter::Int
    cfl::Float64
    norm_R::Float64
    rel_R::Float64
    eq_norms::SVector{5, Float64}
    eq_rel::SVector{5, Float64}
    α::Float64 = 0.0
    gmres_iters::Int = 0
    jvp_evals::Int = 0
    pc_rebuilt::Bool = false
    limiter_frozen::Bool = false
    wall_time_s::Float64 = 0.0
    step_time_s::Float64 = 0.0
    rss_max_mib::Float64 = 0.0
    rss_total_mib::Float64 = 0.0
    heap_total_mib::Float64 = 0.0
end

"""
    NonlinearSolveResult

Summary returned by [`solve_steady!`](@ref).
"""
Base.@kwdef struct NonlinearSolveResult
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
    status::Symbol = converged ? :converged : :max_iterations
    termination_reason::String = converged ? "Converged" : "Stopped"
    limiter_frozen::Bool = false
end

function Base.show(io::IO, r::NonlinearSolveResult)
    print(
        io,
        "NonlinearSolveResult(status=:",
        r.status,
        ", iters=",
        r.n_iters,
        ", rel_R=",
        @sprintf("%.2e", r.final_rel_R),
        ", CFL=",
        @sprintf("%.2e", r.final_cfl),
        ", GMRES=",
        r.total_gmres_iters,
        ", wall=",
        @sprintf("%.2fs", r.wall_time_s),
        ")"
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
residual evaluations performed, final steady residual norm, and per-equation norms.
"""
struct LineSearchResult
    accepted::Bool
    α::Float64
    n_evals::Int
    norm_R::Float64
    eq_norms::SVector{5, Float64}
end

"""
    LinearSolveResult

Diagnostic summary returned by `solve_linear_system!`.
"""
struct LinearSolveResult
    converged::Bool
    n_iters::Int
    rel_residual::Float64
    abs_residual::Float64
    matvec_evals::Int
end

"""
    compute_forcing_term(
        crit::AbstractConvergenceCriterion,
        norm_R::Float64,
        norm_R_prev::Float64,
        η_prev::Float64;
        nl_abs_tol::Float64 = 0.0,
    ) -> Float64

Compute the inexact-Newton Krylov relative tolerance `η_k` from `crit` following
Eisenstat & Walker (1996, Choice 2) and Kelley (2003, p. 63), including the
final-iteration oversolving floor `0.5 * nl_abs_tol / norm_R`.
"""
function compute_forcing_term(
        crit::ConstRelativeResidualDrop,
        ::Float64,
        ::Float64,
        ::Float64;
        nl_abs_tol::Float64 = 0.0
)::Float64
    return crit.value
end

function compute_forcing_term(
        crit::EisenstatWalkerCriterion,
        norm_R::Float64,
        norm_R_prev::Float64,
        η_prev::Float64;
        nl_abs_tol::Float64 = 0.0
)::Float64
    η_safe = if norm_R_prev <= 0.0 || !isfinite(norm_R_prev) || η_prev <= 0.0
        crit.η_init
    else
        η_raw = crit.γ_ew * (norm_R / norm_R_prev)^crit.α_ew
        # Eisenstat-Walker Choice 2 safeguard preventing overly sharp forcing drops.
        η_guard = crit.γ_ew * η_prev^crit.α_ew
        η_cand = η_guard > 0.1 ? max(η_raw, η_guard) : η_raw
        min(crit.η_max, η_cand)
    end
    # Kelley (2003, p. 63) final-iteration floor to prevent oversolving near convergence.
    η_floor = (nl_abs_tol > 0.0 && norm_R > 0.0 && isfinite(norm_R)) ?
              0.5 * nl_abs_tol / norm_R : crit.η_min
    return min(crit.η_max, max(η_safe, max(η_floor, crit.η_min)))
end

function compute_forcing_term(
        crit::AbstractConvergenceCriterion,
        ::Float64,
        ::Float64,
        ::Float64;
        nl_abs_tol::Float64 = 0.0
)::Float64
    error("Linear convergence criterion $(typeof(crit)) is not implemented yet.")
end

"""
    KrylovGmresWorkspace{T<:AbstractFloat, WS}

Reusable linear-solver buffer and `Krylov.GmresWorkspace` allocated once per steady solve
to eliminate repeated multi-megabyte allocations and cross-rank GC pauses.
"""
struct KrylovGmresWorkspace{T <: AbstractFloat, WS}
    b::MPIVector{T}
    gmres_ws::WS
end

function KrylovGmresWorkspace(
        ::Type{T},
        n_owned::Int,
        comm::MPI.Comm,
        restart::Int
) where {T <: AbstractFloat}
    n_vec = 5 * n_owned
    b = MPIVector{T}(Vector{T}(undef, n_vec), comm)
    b_empty = MPIVector{T}(T[], comm)
    kc = Krylov.KrylovConstructor(b; vm_empty = b_empty)
    mem = min(n_vec, restart)
    gmres_ws = Krylov.GmresWorkspace(kc; memory = mem)
    return KrylovGmresWorkspace{T, typeof(gmres_ws)}(b, gmres_ws)
end

function KrylovGmresWorkspace(
        op::JFNKLinearOperator{T},
        lin::LinearSolverConfig
) where {T <: AbstractFloat}
    return KrylovGmresWorkspace(T, op.disc.n_owned, op.comm, lin.restart)
end

"""
    KrylovBicgstabWorkspace{T<:AbstractFloat, WS}

Reusable linear-solver buffer and `Krylov.BicgstabWorkspace` for right-preconditioned
BiCGSTAB solves in primal or discrete adjoint linear systems.
"""
struct KrylovBicgstabWorkspace{T <: AbstractFloat, WS}
    b::MPIVector{T}
    bicgstab_ws::WS
end

function KrylovBicgstabWorkspace(
        ::Type{T},
        n_owned::Int,
        comm::MPI.Comm
) where {T <: AbstractFloat}
    n_vec = 5 * n_owned
    b = MPIVector{T}(Vector{T}(undef, n_vec), comm)
    b_empty = MPIVector{T}(T[], comm)
    kc = Krylov.KrylovConstructor(b; vm_empty = b_empty)
    bicgstab_ws = Krylov.BicgstabWorkspace(kc)
    return KrylovBicgstabWorkspace{T, typeof(bicgstab_ws)}(b, bicgstab_ws)
end

function KrylovBicgstabWorkspace(op::JFNKLinearOperator{T}) where {T <: AbstractFloat}
    return KrylovBicgstabWorkspace(T, op.disc.n_owned, op.comm)
end

@inline function _pack_rhs_vector!(
        b::MPIVector{T},
        rhs_mat::AbstractMatrix{T},
        rhs_sign::T,
        n_owned::Int
)::Float64 where {T <: AbstractFloat}
    b_data = b.data
    @inbounds for i in 1:n_owned
        off = 5 * (i - 1)
        for q in 1:5
            b_data[off + q] = rhs_sign * rhs_mat[q, i]
        end
    end
    return Float64(norm(b))
end

@inline function _unroll_right_precond!(
        sol_mat::AbstractMatrix{T},
        op,
        y_data::AbstractVector{T},
        n_owned::Int
) where {T <: AbstractFloat}
    if op.prec !== nothing
        ldiv!(op.z_buf, op.prec, y_data)
    else
        copyto!(op.z_buf, y_data)
    end
    @inbounds for i in 1:n_owned
        off = 5 * (i - 1)
        for q in 1:5
            sol_mat[q, i] = op.z_buf[off + q]
        end
    end
    return sol_mat
end

function _solve_right_preconditioned_gmres!(
        sol_mat::AbstractMatrix{T},
        op,
        rhs_mat::AbstractMatrix{T},
        rhs_sign::T,
        rtol::Float64,
        max_iters::Int,
        ws::KrylovGmresWorkspace{T};
        on_iter = nothing
)::LinearSolveResult where {T <: AbstractFloat}
    n_owned = op.disc.n_owned
    b = ws.b
    gmres_ws = ws.gmres_ws
    b_norm = _pack_rhs_vector!(b, rhs_mat, rhs_sign, n_owned)
    on_iter !== nothing && on_iter(0, b_norm, b_norm == 0.0 ? 0.0 : 1.0)
    if b_norm == 0.0
        fill!(sol_mat, zero(T))
        return LinearSolveResult(true, 0, 0.0, 0.0, 0)
    end

    op.eval_count[] = 0
    if on_iter === nothing
        Krylov.gmres!(
            gmres_ws,
            op,
            b;
            restart = true,
            rtol = T(rtol),
            atol = zero(T),
            itmax = max_iters,
            history = true
        )
    else
        cb = w -> begin
            res_hist = w.stats.residuals
            if length(res_hist) > 1
                it = length(res_hist) - 1
                abs_r = Float64(res_hist[end])
                on_iter(it, abs_r, abs_r / b_norm)
            end
            return false
        end
        Krylov.gmres!(
            gmres_ws,
            op,
            b;
            restart = true,
            rtol = T(rtol),
            atol = zero(T),
            itmax = max_iters,
            history = true,
            callback = cb
        )
    end

    _unroll_right_precond!(sol_mat, op, gmres_ws.x.data, n_owned)

    stats = gmres_ws.stats
    abs_res = isempty(stats.residuals) ? b_norm : Float64(stats.residuals[end])
    rel_res = abs_res / b_norm
    return LinearSolveResult(
        stats.solved,
        stats.niter,
        rel_res,
        abs_res,
        op.eval_count[]
    )
end

function _solve_right_preconditioned_bicgstab!(
        sol_mat::AbstractMatrix{T},
        op,
        rhs_mat::AbstractMatrix{T},
        rhs_sign::T,
        rtol::Float64,
        max_iters::Int,
        ws::KrylovBicgstabWorkspace{T};
        on_iter = nothing
)::LinearSolveResult where {T <: AbstractFloat}
    n_owned = op.disc.n_owned
    b = ws.b
    bicgstab_ws = ws.bicgstab_ws
    b_norm = _pack_rhs_vector!(b, rhs_mat, rhs_sign, n_owned)
    on_iter !== nothing && on_iter(0, b_norm, b_norm == 0.0 ? 0.0 : 1.0)
    if b_norm == 0.0
        fill!(sol_mat, zero(T))
        return LinearSolveResult(true, 0, 0.0, 0.0, 0)
    end

    op.eval_count[] = 0
    if on_iter === nothing
        Krylov.bicgstab!(
            bicgstab_ws,
            op,
            b;
            rtol = T(rtol),
            atol = zero(T),
            itmax = max_iters,
            history = true
        )
    else
        cb = w -> begin
            res_hist = w.stats.residuals
            if length(res_hist) > 1
                it = length(res_hist) - 1
                abs_r = Float64(res_hist[end])
                on_iter(it, abs_r, abs_r / b_norm)
            end
            return false
        end
        Krylov.bicgstab!(
            bicgstab_ws,
            op,
            b;
            rtol = T(rtol),
            atol = zero(T),
            itmax = max_iters,
            history = true,
            callback = cb
        )
    end

    _unroll_right_precond!(sol_mat, op, bicgstab_ws.x.data, n_owned)

    stats = bicgstab_ws.stats
    abs_res = isempty(stats.residuals) ? b_norm : Float64(stats.residuals[end])
    rel_res = abs_res / b_norm
    return LinearSolveResult(
        stats.solved,
        stats.niter,
        rel_res,
        abs_res,
        op.eval_count[]
    )
end

function _solve_linear_backend!(
        ::AbstractMatrix{T},
        ::JFNKLinearOperator{T},
        ::AbstractMatrix{T},
        ::LinearSolverConfig,
        backend::AbstractLinearSolverBackend,
        ::Float64;
        lin_ws = nothing
) where {T}
    error("Linear solver backend $(typeof(backend)) is not implemented yet.")
end

function _solve_linear_backend!(
        ΔU::AbstractMatrix{T},
        op::JFNKLinearOperator{T},
        R::AbstractMatrix{T},
        lin::LinearSolverConfig,
        ::JuliaNativeBackend,
        tol::Float64;
        lin_ws::Union{Nothing, KrylovGmresWorkspace{T}, KrylovBicgstabWorkspace{T}} = nothing
)::LinearSolveResult where {T}
    solver_upper = uppercase(lin.solver)
    solver_upper in ("GMRES", "BICGSTAB") ||
        error("Linear solver \"$(lin.solver)\" is not implemented yet (use \"GMRES\" or \"BiCGSTAB\").")

    prec_cfg = lin.preconditioner
    prec_cfg isa ILUPreconditionerConfig ||
        error("Preconditioner $(typeof(prec_cfg)) is not implemented yet.")
    prec_cfg.fillin_level == 0 ||
        error("ILU fillin_level=$(prec_cfg.fillin_level) is not implemented yet (use 0).")
    prec_cfg.ras_overlap == 0 ||
        error("RAS overlap=$(prec_cfg.ras_overlap) is not implemented yet (use 0).")

    if solver_upper == "BICGSTAB"
        ws = lin_ws isa KrylovBicgstabWorkspace{T} ? lin_ws : KrylovBicgstabWorkspace(op)
        return _solve_right_preconditioned_bicgstab!(
            ΔU, op, R, -one(T), tol, lin.max_iterations, ws
        )
    end
    ws = lin_ws isa KrylovGmresWorkspace{T} ? lin_ws : KrylovGmresWorkspace(op, lin)
    return _solve_right_preconditioned_gmres!(
        ΔU, op, R, -one(T), tol, lin.max_iterations, ws
    )
end

"""
    solve_linear_system!(
        ΔU::AbstractMatrix{T},
        op::JFNKLinearOperator{T},
        R::AbstractMatrix{T},
        cfg::SimulationConfig;
        rtol::Union{Nothing, Float64} = nothing,
        norm_R::Float64 = 1.0,
        norm_R_prev::Float64 = 0.0,
        η_prev::Float64 = 0.0,
        nl_abs_tol::Float64 = 0.0,
        lin_ws = nothing,
    ) -> LinearSolveResult

Solve `(V/Δτ + ∂R/∂U) ΔU = -R` using the configured linear solver backend, with fused
right-preconditioned GMRES/BiCGSTAB and unrolling back-substitution `ΔU = P⁻¹ y`.
"""
function solve_linear_system!(
        ΔU::AbstractMatrix{T},
        op::JFNKLinearOperator{T},
        R::AbstractMatrix{T},
        cfg::SimulationConfig;
        rtol::Union{Nothing, Float64} = nothing,
        norm_R::Float64 = 1.0,
        norm_R_prev::Float64 = 0.0,
        η_prev::Float64 = 0.0,
        nl_abs_tol::Float64 = 0.0,
        lin_ws::Union{Nothing, KrylovGmresWorkspace{T}, KrylovBicgstabWorkspace{T}} = nothing
)::LinearSolveResult where {T}
    lin = cfg.solver.linear_solver
    tol = rtol !== nothing ? rtol :
          compute_forcing_term(
        lin.convergence_criteria,
        norm_R,
        norm_R_prev,
        η_prev;
        nl_abs_tol = nl_abs_tol
    )
    return _solve_linear_backend!(ΔU, op, R, lin, lin.backend, tol; lin_ws = lin_ws)
end

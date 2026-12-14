"""
    _solve_adjoint_krylov!(
        ψ_owned::AbstractMatrix{T},
        op::AdjointLinearOperator{T},
        rhs_mat::AbstractMatrix{T},
        rtol::Float64,
        max_iterations::Int,
        krylov_ws;
        on_iter = nothing,
    ) -> LinearSolveResult

Solve `(V/Δτ + (∂R/∂U)ᵀ) ψ = rhs_mat` using the shared right-preconditioned Krylov
GMRES or BiCGSTAB driver and transposed `BlockILU0` preconditioning.
"""
function _solve_adjoint_krylov!(
        ψ_owned::AbstractMatrix{T},
        op::AdjointLinearOperator{T},
        rhs_mat::AbstractMatrix{T},
        rtol::Float64,
        max_iterations::Int,
        krylov_ws::KrylovGmresWorkspace{T};
        on_iter = nothing
)::LinearSolveResult where {T <: AbstractFloat}
    return _solve_right_preconditioned_gmres!(
        ψ_owned, op, rhs_mat, one(T), rtol, max_iterations, krylov_ws;
        on_iter = on_iter
    )
end

function _solve_adjoint_krylov!(
        ψ_owned::AbstractMatrix{T},
        op::AdjointLinearOperator{T},
        rhs_mat::AbstractMatrix{T},
        rtol::Float64,
        max_iterations::Int,
        krylov_ws::KrylovBicgstabWorkspace{T};
        on_iter = nothing
)::LinearSolveResult where {T <: AbstractFloat}
    return _solve_right_preconditioned_bicgstab!(
        ψ_owned, op, rhs_mat, one(T), rtol, max_iterations, krylov_ws;
        on_iter = on_iter
    )
end

function _solve_adjoint_gmres!(
        ψ_owned::AbstractMatrix{T},
        op::AdjointLinearOperator{T},
        rhs_mat::AbstractMatrix{T},
        adj_cfg::AdjointSolverConfig,
        krylov_ws;
        on_iter = nothing
)::LinearSolveResult where {T <: AbstractFloat}
    return _solve_adjoint_krylov!(
        ψ_owned, op, rhs_mat, adj_cfg.tolerance, adj_cfg.max_iterations, krylov_ws;
        on_iter = on_iter
    )
end

function _add_diagonal_time_term!(
        M_T::BlockCSRMatrix{T},
        M_T_base::BlockCSRMatrix{T},
        vols::AbstractVector{T},
        Δτ::AbstractVector{T}
) where {T <: AbstractFloat}
    copyto!(M_T.blocks, M_T_base.blocks)
    eye5 = SMatrix{5, 5, T, 25}(I)
    blocks = M_T.blocks
    diag_ptr = M_T.diag_ptr
    @inbounds for i in 1:(M_T.n_blocks)
        d_i = diag_ptr[i]
        blocks[d_i] = blocks[d_i] + (vols[i] / Δτ[i]) * eye5
    end
    return M_T
end

"""
    _solve_adjoint_ptc!(
        ψ_owned::AbstractMatrix{Float64},
        op_steady::AdjointLinearOperator{Float64},
        rhs_mat::Matrix{Float64},
        U::Matrix{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        M1_T_base::BlockCSRMatrix{Float64},
        M1_T::BlockCSRMatrix{Float64},
        ilu_T::BlockILU0Preconditioner{Float64},
        Δτ::Vector{Float64},
        adj_cfg::AdjointSolverConfig,
        krylov_ws,
        comm::MPI.Comm;
        freeze_limiter::Bool = false,
        on_step = nothing,
    ) -> LinearSolveResult

Solve `(∂R/∂U)ᵀ ψ = (∂J/∂U)ᵀ` using an outer adjoint pseudo-transient continuation
defect-correction loop that reuses the static transposed steady Jacobian `M1_T_base`
(updating only diagonal `(V_i / Δτ_i) I₅` blocks per step) and evolves CFL via the
primal `AbstractPTCConfig` SER schedule.
"""
function _solve_adjoint_ptc!(
        ψ_owned::AbstractMatrix{Float64},
        op_steady::AdjointLinearOperator{Float64},
        rhs_mat::Matrix{Float64},
        U::Matrix{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        M1_T_base::BlockCSRMatrix{Float64},
        M1_T::BlockCSRMatrix{Float64},
        ilu_T::BlockILU0Preconditioner{Float64},
        Δτ::Vector{Float64},
        adj_cfg::AdjointSolverConfig,
        krylov_ws,
        comm::MPI.Comm;
        freeze_limiter::Bool = false,
        on_step = nothing
)::LinearSolveResult
    ptc = adj_cfg.ptc
    ptc !== nothing || error("`_solve_adjoint_ptc!` requires `adj_cfg.ptc !== nothing`.")
    n_owned = disc.n_owned
    n_vec = 5 * n_owned
    fill!(ψ_owned, 0.0)

    b_mpi = MPIVector{Float64}(Vector{Float64}(undef, n_vec), comm)
    @inbounds for i in 1:n_owned
        off = 5 * (i - 1)
        for q in 1:5
            b_mpi.data[off + q] = rhs_mat[q, i]
        end
    end
    b_norm = Float64(norm(b_mpi))
    b_norm == 0.0 && return LinearSolveResult(true, 0, 0.0, 0.0, 0)

    Ax_vec = Vector{Float64}(undef, n_vec)
    r_adj_mat = copy(rhs_mat)
    r_try_mat = Matrix{Float64}(undef, 5, n_owned)
    r_mpi = MPIVector{Float64}(Vector{Float64}(undef, n_vec), comm)
    Δψ_owned = Matrix{Float64}(undef, 5, n_owned)
    ψ_try = Matrix{Float64}(undef, 5, n_owned)

    # Allocate the time-shifted operator once; `Δτ` and `ilu_T` are updated in place each step.
    op_ptc = AdjointLinearOperator(
        U, Δτ, disc, ws;
        prec = ilu_T, comm = comm,
        order = disc.accuracy_order, include_time_term = true,
        exchange_halo = true, freeze_limiter = freeze_limiter
    )

    cfl = initial_cfl(ptc)
    cfl_max_val = ptc isa SwitchedEvolutionRelaxationConfig ? ptc.cfl_max : Inf
    total_iters = 0
    total_evals = 0
    abs_res = b_norm
    rel_res = 1.0
    converged = rel_res <= adj_cfg.tolerance

    on_step !== nothing && on_step(total_iters, abs_res, rel_res, 0, cfl)
    converged && return LinearSolveResult(true, 0, rel_res, abs_res, 0)

    for step in 1:(adj_cfg.ptc_max_steps)
        compute_local_timestep!(Δτ, U, disc, cfl)
        _add_diagonal_time_term!(M1_T, M1_T_base, disc.geom.volumes, Δτ)
        factorize!(ilu_T, M1_T)

        kelley_floor = 0.5 * adj_cfg.tolerance / max(rel_res, 1.0e-30)
        raw_inner = cfl >= cfl_max_val ? kelley_floor :
                    max(adj_cfg.ptc_inner_rtol, kelley_floor)
        inner_rtol = clamp(raw_inner, adj_cfg.tolerance * 0.1, 0.5)

        lin_step = _solve_adjoint_krylov!(
            Δψ_owned, op_ptc, r_adj_mat, inner_rtol, adj_cfg.max_iterations, krylov_ws
        )
        total_iters += lin_step.n_iters
        total_evals += lin_step.matvec_evals

        step_finite = true
        @inbounds for i in eachindex(ψ_try)
            val = ψ_owned[i] + Δψ_owned[i]
            if !isfinite(val)
                step_finite = false
                break
            end
            ψ_try[i] = val
        end
        if comm != MPI.COMM_NULL
            step_finite = MPI.Allreduce(step_finite ? Int32(1) : Int32(0), min, comm) ==
                          Int32(1)
        end
        if !step_finite
            cfl = shrink_cfl(ptc, cfl)
            continue
        end

        compute_vjp!(Ax_vec, op_steady, vec(ψ_try); apply_prec = false)
        total_evals += 1
        @inbounds for i in 1:n_owned
            off = 5 * (i - 1)
            for q in 1:5
                ri = rhs_mat[q, i] - Ax_vec[off + q]
                r_try_mat[q, i] = ri
                r_mpi.data[off + q] = ri
            end
        end
        abs_res_next = Float64(norm(r_mpi))
        if !isfinite(abs_res_next)
            cfl = shrink_cfl(ptc, cfl)
            continue
        end

        copyto!(ψ_owned, ψ_try)
        copyto!(r_adj_mat, r_try_mat)
        cfl = lin_step.converged ?
              update_cfl(ptc, cfl, abs_res_next, abs_res) :
              shrink_cfl(ptc, cfl)
        abs_res = abs_res_next
        rel_res = abs_res / b_norm

        on_step !== nothing && on_step(total_iters, abs_res, rel_res, step, cfl)
        if rel_res <= adj_cfg.tolerance
            converged = true
            break
        end
    end

    return LinearSolveResult(converged, total_iters, rel_res, abs_res, total_evals)
end

"""
    _solve_adjoint_gmres!(
        ψ_owned::AbstractMatrix{T},
        op::AdjointLinearOperator{T},
        rhs_mat::AbstractMatrix{T},
        adj_cfg::AdjointSolverConfig,
        gmres_ws::KrylovGmresWorkspace{T};
        on_iter = nothing,
    ) -> LinearSolveResult

Solve `(V/Δτ + (∂R/∂U)ᵀ) ψ = rhs_mat` using the shared right-preconditioned Krylov GMRES
driver and transposed `BlockILU0` preconditioning.
"""
function _solve_adjoint_gmres!(
        ψ_owned::AbstractMatrix{T},
        op::AdjointLinearOperator{T},
        rhs_mat::AbstractMatrix{T},
        adj_cfg::AdjointSolverConfig,
        gmres_ws::KrylovGmresWorkspace{T};
        on_iter = nothing
)::LinearSolveResult where {T <: AbstractFloat}
    return _solve_right_preconditioned_gmres!(
        ψ_owned, op, rhs_mat, one(T), adj_cfg.tolerance, adj_cfg.max_iterations, gmres_ws;
        on_iter = on_iter
    )
end

"""
    _solve_adjoint_ptc!(
        ψ_owned::AbstractMatrix{Float64},
        op_steady::AdjointLinearOperator{Float64},
        rhs_mat::Matrix{Float64},
        U::Matrix{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        M1::BlockCSRMatrix{Float64},
        M1_T::BlockCSRMatrix{Float64},
        ilu_T::BlockILU0Preconditioner{Float64},
        Δτ::Vector{Float64},
        adj_cfg::AdjointSolverConfig,
        gmres_ws::KrylovGmresWorkspace{Float64},
        comm::MPI.Comm;
        on_step = nothing,
    ) -> LinearSolveResult

Solve `(∂R/∂U)ᵀ ψ = (∂J/∂U)ᵀ` using an outer adjoint pseudo-transient continuation
defect-correction loop preconditioned with `(V/Δτ + M₁ᵀ)` and geometric CFL growth.
"""
function _solve_adjoint_ptc!(
        ψ_owned::AbstractMatrix{Float64},
        op_steady::AdjointLinearOperator{Float64},
        rhs_mat::Matrix{Float64},
        U::Matrix{Float64},
        disc::SpatialDiscretization{Float64},
        ws::ResidualWorkspace{Float64},
        M1::BlockCSRMatrix{Float64},
        M1_T::BlockCSRMatrix{Float64},
        ilu_T::BlockILU0Preconditioner{Float64},
        Δτ::Vector{Float64},
        adj_cfg::AdjointSolverConfig,
        gmres_ws::KrylovGmresWorkspace{Float64},
        comm::MPI.Comm;
        on_step = nothing
)::LinearSolveResult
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
    r_adj_mat = Matrix{Float64}(undef, 5, n_owned)
    r_mpi = MPIVector{Float64}(Vector{Float64}(undef, n_vec), comm)
    Δψ_owned = Matrix{Float64}(undef, 5, n_owned)

    cfl = adj_cfg.ptc_cfl
    total_iters = 0
    total_evals = 0
    rel_res = 1.0
    abs_res = b_norm
    converged = false

    for step in 1:100
        compute_vjp!(Ax_vec, op_steady, vec(ψ_owned); apply_prec = false)
        total_evals += 1
        @inbounds for i in 1:n_owned
            off = 5 * (i - 1)
            for q in 1:5
                ri = rhs_mat[q, i] - Ax_vec[off + q]
                r_adj_mat[q, i] = ri
                r_mpi.data[off + q] = ri
            end
        end
        abs_res = Float64(norm(r_mpi))
        rel_res = abs_res / b_norm
        on_step !== nothing && on_step(total_iters, abs_res, rel_res, step - 1, cfl)
        if rel_res <= adj_cfg.tolerance
            converged = true
            break
        end

        compute_local_timestep!(Δτ, U, disc, cfl)
        assemble_jacobian_1st!(M1, U, Δτ, disc, comm; include_time_term = true)
        transpose_block_csr!(M1_T, M1)
        factorize!(ilu_T, M1_T)

        op_ptc = AdjointLinearOperator(
            U, Δτ, disc, ws;
            prec = ilu_T, comm = comm,
            order = disc.accuracy_order, include_time_term = true,
            exchange_halo = true, freeze_limiter = false
        )
        inner_rtol = cfl >= 1.0e8 ? min(0.1, adj_cfg.tolerance / max(rel_res, 1.0e-15)) :
                     1.0e-2
        inner_cfg = AdjointSolverConfig(
            adj_cfg.restart,
            adj_cfg.max_iterations,
            clamp(inner_rtol, adj_cfg.tolerance * 0.1, 0.1),
            adj_cfg.export_vtk,
            adj_cfg.vtk_prefix,
            adj_cfg.sensitivity_file,
            cfl
        )
        lin_step = _solve_adjoint_gmres!(Δψ_owned, op_ptc, r_adj_mat, inner_cfg, gmres_ws)
        total_iters += lin_step.n_iters
        total_evals += lin_step.matvec_evals
        @inbounds for i in eachindex(ψ_owned)
            ψ_owned[i] += Δψ_owned[i]
        end

        cfl = min(1.0e12, 4.0 * cfl)
        if !lin_step.converged && step >= 20 && rel_res > 0.5
            break
        end
    end

    return LinearSolveResult(converged, total_iters, rel_res, abs_res, total_evals)
end

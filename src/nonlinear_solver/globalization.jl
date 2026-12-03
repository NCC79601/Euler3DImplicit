"""
    LineSearchResult

Outcome returned by [`line_search!`](@ref), recording step acceptance, step size `α`,
residual evaluations performed, final residual norm, per-equation norms, and whether a
Kelley 3-point quadratic prediction step was proposed.
"""
struct LineSearchResult
    accepted::Bool
    α::Float64
    n_evals::Int
    norm_R::Float64
    eq_norms::SVector{5, Float64}
    used_quadratic::Bool
end

"""
    compute_residual_norms(
        R::AbstractMatrix{T},
        n_owned::Int,
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Tuple{Float64, SVector{5, Float64}}

Compute the global L2 residual norm across `1:n_owned` and the individual L2 norms of all
five conservative equations `(ρ, ρu, ρv, ρw, ρE)ᵀ`.
"""
function compute_residual_norms(
        R::AbstractMatrix{T},
        n_owned::Int,
        comm::MPI.Comm = MPI.COMM_NULL
)::Tuple{Float64, SVector{5, Float64}} where {T}
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    @inbounds for i in 1:n_owned
        r1 = Float64(R[1, i])
        r2 = Float64(R[2, i])
        r3 = Float64(R[3, i])
        r4 = Float64(R[4, i])
        r5 = Float64(R[5, i])
        s1 += r1 * r1
        s2 += r2 * r2
        s3 += r3 * r3
        s4 += r4 * r4
        s5 += r5 * r5
    end
    if comm == MPI.COMM_NULL
        eq_norms = SVector{5, Float64}(sqrt(s1), sqrt(s2), sqrt(s3), sqrt(s4), sqrt(s5))
        total_norm = sqrt(s1 + s2 + s3 + s4 + s5)
        return total_norm, eq_norms
    end
    buf = Float64[s1, s2, s3, s4, s5]
    MPI.Allreduce!(buf, +, comm)
    eq_norms = SVector{5, Float64}(
        sqrt(buf[1]), sqrt(buf[2]), sqrt(buf[3]), sqrt(buf[4]), sqrt(buf[5])
    )
    total_norm = sqrt(buf[1] + buf[2] + buf[3] + buf[4] + buf[5])
    return total_norm, eq_norms
end

"""
    check_state_positivity(
        U::AbstractMatrix{T},
        n_owned::Int,
        gas::GasProperties,
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Bool

Verify across all MPI ranks that every owned node in `U` is finite with `ρ > 0` and
`p > 0`.
"""
function check_state_positivity(
        U::AbstractMatrix{T},
        n_owned::Int,
        gas::GasProperties,
        comm::MPI.Comm = MPI.COMM_NULL
)::Bool where {T}
    local_ok = true
    @inbounds for i in 1:n_owned
        u1, u2, u3, u4, u5 = U[1, i], U[2, i], U[3, i], U[4, i], U[5, i]
        if !(isfinite(u1) && isfinite(u2) && isfinite(u3) && isfinite(u4) &&
             isfinite(u5)) ||
           u1 <= zero(T)
            local_ok = false
            break
        end
        if pressure(SVector{5, T}(u1, u2, u3, u4, u5), gas) <= zero(T)
            local_ok = false
            break
        end
    end
    comm == MPI.COMM_NULL && return local_ok
    return MPI.Allreduce(local_ok ? Int32(1) : Int32(0), min, comm) == Int32(1)
end

"""
    check_state_update(
        U_try::AbstractMatrix{T},
        U_curr::AbstractMatrix{T},
        n_owned::Int,
        gas::GasProperties,
        max_rel_change::Float64,
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Bool

Verify across all MPI ranks that `U_try` is finite, positive (`ρ > 0`, `p > 0`), and
does not drop density or pressure below `(1 - max_rel_change)` times `U_curr`.
"""
function check_state_update(
        U_try::AbstractMatrix{T},
        U_curr::AbstractMatrix{T},
        n_owned::Int,
        gas::GasProperties,
        max_rel_change::Float64,
        comm::MPI.Comm = MPI.COMM_NULL
)::Bool where {T}
    min_ratio = T(max(1.0 - max_rel_change, 0.0))
    enforce_rel = max_rel_change < 1.0
    local_ok = true
    @inbounds for i in 1:n_owned
        u1, u2, u3, u4, u5 = U_try[1, i], U_try[2, i], U_try[3, i], U_try[4, i], U_try[5, i]
        if !(isfinite(u1) && isfinite(u2) && isfinite(u3) && isfinite(u4) &&
             isfinite(u5)) ||
           u1 <= zero(T)
            local_ok = false
            break
        end
        p_try = pressure(SVector{5, T}(u1, u2, u3, u4, u5), gas)
        if p_try <= zero(T)
            local_ok = false
            break
        end
        if enforce_rel
            c1 = U_curr[1, i]
            p_curr = pressure(
                SVector{5, T}(c1, U_curr[2, i], U_curr[3, i], U_curr[4, i], U_curr[5, i]),
                gas
            )
            if u1 < min_ratio * c1 || p_try < min_ratio * p_curr
                local_ok = false
                break
            end
        end
    end
    comm == MPI.COMM_NULL && return local_ok
    return MPI.Allreduce(local_ok ? Int32(1) : Int32(0), min, comm) == Int32(1)
end

@inline function _smooth_rise_factor(
        ls::BacktrackingLineSearchConfig, cfl::Float64
)::Float64
    (ls.μ_rise <= 1.0 || ls.cfl_ref <= 0.0) && return 1.0
    return 1.0 + (ls.μ_rise - 1.0) * exp(-(cfl / ls.cfl_ref)^2)
end

@inline function _kelley_quadratic_step(
        α1::Float64,
        ϕ1::Float64,
        α2::Float64,
        ϕ2::Float64,
        ϕ0::Float64,
        σ_min::Float64,
        σ_max::Float64
)::Union{Nothing, Float64}
    (isfinite(ϕ0) && isfinite(ϕ1) && isfinite(ϕ2)) || return nothing
    α1 > α2 > 0.0 || return nothing
    # Fit parabola ϕ(α) ≈ ϕ0 + b α + a α² through (0, ϕ0), (α1, ϕ1), (α2, ϕ2).
    d1 = (ϕ1 - ϕ0) / α1
    d2 = (ϕ2 - ϕ0) / α2
    a = (d1 - d2) / (α1 - α2)
    b = d2 - a * α2
    if isfinite(a) && isfinite(b) && a > 0.0 && b < 0.0
        α_q = -b / (2.0 * a)
        return clamp(α_q, σ_min * α2, σ_max * α2)
    end
    return nothing
end

function line_search!(
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::SpatialDiscretization{T},
        ::ResidualWorkspace{T},
        ::Float64,
        ::Float64,
        ::Float64,
        ls::AbstractLineSearchConfig,
        ::MPI.Comm = MPI.COMM_NULL;
        freeze_limiter::Bool = false,
        order::Int = 2
)::LineSearchResult where {T}
    error("Line search strategy $(typeof(ls)) is not implemented yet.")
end

"""
    line_search!(
        U_try, R_try, U, ΔU, disc, ws, norm_R_curr, norm_R_ref, cfl, ls, comm;
        freeze_limiter = false,
        order = disc.accuracy_order,
    ) -> LineSearchResult

Perform Zhang-Hager non-monotone positivity- and relative-update-constrained backtracking
line search with Gaussian smooth CFL rise envelope and optional Kelley 3-point quadratic
step prediction.
"""
function line_search!(
        U_try::AbstractMatrix{T},
        R_try::AbstractMatrix{T},
        U::AbstractMatrix{T},
        ΔU::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        norm_R_curr::Float64,
        norm_R_ref::Float64,
        cfl::Float64,
        ls::BacktrackingLineSearchConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        freeze_limiter::Bool = false,
        order::Int = disc.accuracy_order
)::LineSearchResult where {T}
    n_owned = disc.n_owned
    μ_eff = _smooth_rise_factor(ls, cfl)

    α = ls.α_init
    prev_α = NaN
    prev_ϕ = NaN
    ϕ0 = norm_R_curr^2
    used_quadratic = false
    n_evals = 0

    for _ in 1:(ls.max_steps)
        @inbounds for i in 1:n_owned
            for q in 1:5
                U_try[q, i] = U[q, i] + T(α) * ΔU[q, i]
            end
        end

        if check_state_update(U_try, U, n_owned, disc.gas, ls.max_rel_change, comm)
            compute_residual!(
                R_try, U_try, disc, ws, comm;
                freeze_limiter = freeze_limiter, order = order
            )
            n_evals += 1
            norm_try, eq_try = compute_residual_norms(R_try, n_owned, comm)
            # Apply the low-CFL rise envelope only to the current residual norm; never inflate
            # the Zhang-Hager non-monotone reference `norm_R_ref` so strict Lyapunov descent
            # holds once the Gaussian envelope vanishes below `c1`.
            rhs = max(
                (1.0 - ls.c1 * α) * norm_R_ref,
                (μ_eff - 1.0) > ls.c1 ? μ_eff * norm_R_curr : 0.0
            )
            if isfinite(norm_try) && norm_try <= rhs
                return LineSearchResult(true, α, n_evals, norm_try, eq_try, used_quadratic)
            end

            ϕ_curr = norm_try^2
            α_next = if ls.use_quadratic_model && isfinite(prev_α) && isfinite(prev_ϕ)
                q_step = _kelley_quadratic_step(
                    prev_α, prev_ϕ, α, ϕ_curr, ϕ0, ls.σ_min, ls.σ_max
                )
                if q_step !== nothing
                    used_quadratic = true
                    q_step
                else
                    ls.shrink * α
                end
            else
                ls.shrink * α
            end
            prev_α = α
            prev_ϕ = ϕ_curr
            α = α_next
        else
            prev_α = NaN
            prev_ϕ = NaN
            α *= ls.shrink
        end

        α < ls.α_min && break
    end

    zero_eq = SVector{5, Float64}(0.0, 0.0, 0.0, 0.0, 0.0)
    return LineSearchResult(false, 0.0, n_evals, Inf, zero_eq, used_quadratic)
end

function line_search!(
        U_try::AbstractMatrix{T},
        R_try::AbstractMatrix{T},
        U::AbstractMatrix{T},
        ΔU::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        norm_R_curr::Float64,
        cfl::Float64,
        ::Int,
        ls::AbstractLineSearchConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        freeze_limiter::Bool = false,
        order::Int = disc.accuracy_order
)::LineSearchResult where {T}
    return line_search!(
        U_try, R_try, U, ΔU, disc, ws, norm_R_curr, norm_R_curr, cfl, ls, comm;
        freeze_limiter = freeze_limiter, order = order
    )
end

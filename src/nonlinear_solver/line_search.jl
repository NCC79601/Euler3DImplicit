@inline function _quadratic_backtrack_step(
        α::Float64,
        ϕ::Float64,
        ϕ0::Float64,
        dϕ0::Float64,
        σ_min::Float64,
        σ_max::Float64
)::Union{Nothing, Float64}
    (isfinite(ϕ0) && isfinite(dϕ0) && isfinite(ϕ) && α > 0.0 && dϕ0 < 0.0) || return nothing
    denom = ϕ - ϕ0 - dϕ0 * α
    if isfinite(denom) && denom > 0.0
        α_q = (-dϕ0 * α * α) / (2.0 * denom)
        if isfinite(α_q) && α_q > 0.0
            return clamp(α_q, σ_min * α, σ_max * α)
        end
    end
    return nothing
end

"""
    _polynomial_backtrack_step(
        α_curr, ϕ_curr, ϕ0, dϕ0, σ_min, σ_max;
        α_prev = NaN, ϕ_prev = NaN,
    ) -> Union{Nothing, Float64}

Compute a safeguarded polynomial backtracking step in `[σ_min * α_curr, σ_max * α_curr]`.
Uses a 2-point quadratic model through `(0, ϕ0, dϕ0)` and `(α_curr, ϕ_curr)` on the first
backtrack, and a 3-point cubic model (falling back to 2-point quadratic if non-convex or
ill-conditioned) on subsequent backtracks (Dennis & Schnabel 1996, §6.3.2).
"""
@inline function _polynomial_backtrack_step(
        α_curr::Float64,
        ϕ_curr::Float64,
        ϕ0::Float64,
        dϕ0::Float64,
        σ_min::Float64,
        σ_max::Float64;
        α_prev::Float64 = NaN,
        ϕ_prev::Float64 = NaN
)::Union{Nothing, Float64}
    (isfinite(ϕ0) && isfinite(dϕ0) && isfinite(ϕ_curr) && α_curr > 0.0 && dϕ0 < 0.0) ||
        return nothing
    if isfinite(α_prev) && isfinite(ϕ_prev) && α_prev > α_curr
        q1 = (ϕ_prev - ϕ0 - dϕ0 * α_prev) / (α_prev * α_prev)
        q2 = (ϕ_curr - ϕ0 - dϕ0 * α_curr) / (α_curr * α_curr)
        inv_dα = 1.0 / (α_prev - α_curr)
        a = (q1 - q2) * inv_dα
        b = (α_prev * q2 - α_curr * q1) * inv_dα
        if isfinite(a) && isfinite(b)
            D = b * b - 3.0 * a * dϕ0
            if isfinite(D) && D >= 0.0
                sD = sqrt(D)
                # Cancellation-free local minimizer (c''(α) = +2√D ≥ 0).
                α_c = if b > 0.0
                    (-dϕ0) / (b + sD)
                elseif a > 0.0
                    (-b + sD) / (3.0 * a)
                else
                    NaN
                end
                if isfinite(α_c) && α_c > 0.0
                    return clamp(α_c, σ_min * α_curr, σ_max * α_curr)
                end
            end
        end
    end
    return _quadratic_backtrack_step(α_curr, ϕ_curr, ϕ0, dϕ0, σ_min, σ_max)
end

function line_search!(
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::AbstractVector{T},
        ::SpatialDiscretization{T},
        ::ResidualWorkspace{T},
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
        U_try, R_try, U, ΔU, Δτ, disc, ws, norm_R_curr, ls, comm;
        freeze_limiter = false,
        order = disc.accuracy_order,
    ) -> LineSearchResult

Perform monotone Armijo backtracking line search on the PTC nonlinear residual
`G_k(U) = D_k (U - U_k) + R(U)` with merit function `ϕ(α) = 0.5 ||G_k(U_k + α ΔU)||_2^2`,
analytical positivity/relative-change step limiting, and 2-point quadratic / 3-point cubic
polynomial backtracking. Returns the accepted steady residual norm `||R(U_try)||_2` and
per-equation steady norms.
"""
function line_search!(
        U_try::AbstractMatrix{T},
        R_try::AbstractMatrix{T},
        U::AbstractMatrix{T},
        ΔU::AbstractMatrix{T},
        Δτ::AbstractVector{T},
        disc::SpatialDiscretization{T},
        ws::ResidualWorkspace{T},
        norm_R_curr::Float64,
        ls::BacktrackingLineSearchConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        freeze_limiter::Bool = false,
        order::Int = disc.accuracy_order
)::LineSearchResult where {T}
    n_owned = disc.n_owned
    zero_eq = SVector{5, Float64}(0.0, 0.0, 0.0, 0.0, 0.0)

    α = _compute_positivity_step_limit(U, ΔU, disc, ls.max_rel_change, ls.α_init, comm)
    if α <= 0.0 || α < ls.α_min
        return LineSearchResult(false, 0.0, 0, Inf, zero_eq)
    end

    ϕ0 = 0.5 * norm_R_curr * norm_R_curr
    dϕ0 = -2.0 * ϕ0
    prev_α = NaN
    prev_ϕ = NaN
    n_evals = 0
    reduce_buf = comm == MPI.COMM_NULL ? nothing : Vector{Float64}(undef, 6)

    for _ in 1:(ls.max_steps)
        @inbounds for i in 1:n_owned
            for q in 1:5
                U_try[q, i] = U[q, i] + T(α) * ΔU[q, i]
            end
        end

        if check_state_positivity(U_try, n_owned, disc.gas, comm)
            compute_residual!(
                R_try, U_try, disc, ws, comm;
                freeze_limiter = freeze_limiter, order = order
            )
            n_evals += 1
            norm_G, norm_R_try, eq_try = _compute_ptc_and_steady_norms(
                R_try, ΔU, Δτ, disc.geom.volumes, α, n_owned, comm, reduce_buf
            )
            rhs_G = sqrt(max(1.0 - 2.0 * ls.c1 * α, 0.0)) * norm_R_curr
            if isfinite(norm_G) && isfinite(norm_R_try) && norm_G <= rhs_G
                return LineSearchResult(true, α, n_evals, norm_R_try, eq_try)
            end

            ϕ_curr = 0.5 * norm_G * norm_G
            α_next = if ls.use_quadratic_model
                p_step = _polynomial_backtrack_step(
                    α, ϕ_curr, ϕ0, dϕ0, ls.σ_min, ls.σ_max;
                    α_prev = prev_α, ϕ_prev = prev_ϕ
                )
                p_step !== nothing ? p_step : ls.shrink * α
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

    return LineSearchResult(false, 0.0, n_evals, Inf, zero_eq)
end

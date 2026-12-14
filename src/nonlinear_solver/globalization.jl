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

"""
    _compute_positivity_step_limit(
        U::AbstractMatrix{T},
        ΔU::AbstractMatrix{T},
        n_owned::Int,
        gas::GasProperties,
        max_rel_change::Float64,
        α_init::Float64,
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Float64

Compute the exact analytical maximum admissible step size `α₀ ≤ α_init` across all MPI
ranks guaranteeing `ρ(α) ≥ (1 - δ) ρ` and `p(α) ≥ (1 - δ) p₀` (`δ = max_rel_change`) at
every owned vertex. Applies a `0.99` safety margin whenever `α_bound < α_init` (or when
`δ ≥ 1` and `α_bound == α_init`), and returns `0.0` if any component of `ΔU` is non-finite.
"""
function _compute_positivity_step_limit(
        U::AbstractMatrix{T},
        ΔU::AbstractMatrix{T},
        n_owned::Int,
        gas::GasProperties,
        max_rel_change::Float64,
        α_init::Float64,
        comm::MPI.Comm = MPI.COMM_NULL
)::Float64 where {T}
    δ = clamp(max_rel_change, 0.0, 1.0)
    one_m_δ = 1.0 - δ
    γm1 = gas.γm1
    inv_γm1 = gas.inv_γm1
    α_loc = Inf

    @inbounds for i in 1:n_owned
        ρ = Float64(U[1, i])
        mx = Float64(U[2, i])
        my = Float64(U[3, i])
        mz = Float64(U[4, i])
        E = Float64(U[5, i])

        dρ = Float64(ΔU[1, i])
        dmx = Float64(ΔU[2, i])
        dmy = Float64(ΔU[3, i])
        dmz = Float64(ΔU[4, i])
        dE = Float64(ΔU[5, i])

        if !(isfinite(dρ) && isfinite(dmx) && isfinite(dmy) && isfinite(dmz) &&
             isfinite(dE))
            α_loc = 0.0
            break
        end

        m2 = mx * mx + my * my + mz * mz
        p0 = γm1 * (E - 0.5 * m2 / ρ)
        if !(isfinite(ρ) && ρ > 0.0 && isfinite(p0) && p0 > 0.0)
            α_loc = 0.0
            break
        end

        # 1. Linear density constraint: ρ + α Δρ ≥ (1 - δ) ρ.
        if dρ < 0.0
            α_ρ = (δ * ρ) / (-dρ)
            if α_ρ < α_loc
                α_loc = α_ρ
            end
        end

        # 2. Exact quadratic pressure constraint Q(α) = A α² + B α + C ≥ 0.
        E_tilde = E - one_m_δ * p0 * inv_γm1
        A = 2.0 * dρ * dE - (dmx * dmx + dmy * dmy + dmz * dmz)
        B = 2.0 * ρ * dE + 2.0 * dρ * E_tilde - 2.0 * (mx * dmx + my * dmy + mz * dmz)
        C = 2.0 * ρ * δ * p0 * inv_γm1

        α_p = Inf
        if A < 0.0
            Δ = B * B - 4.0 * A * C
            sΔ = sqrt(max(Δ, 0.0))
            α_p = B >= 0.0 ? (B + sΔ) / (-2.0 * A) : (2.0 * C) / (-B + sΔ)
        elseif B < 0.0
            # Covers A == 0 (linear decay -C/B) and convex dip A > 0 with B² - 4AC > 0.
            Δ = B * B - 4.0 * A * C
            if Δ > 0.0
                α_p = (2.0 * C) / (-B + sqrt(Δ))
            end
        end

        if isnan(α_p)
            α_loc = 0.0
            break
        elseif α_p < α_loc
            α_loc = α_p
        end
    end

    α_bound = comm == MPI.COMM_NULL ? α_loc : MPI.Allreduce(α_loc, min, comm)
    if isnan(α_bound) || α_bound <= 0.0
        return 0.0
    elseif α_bound < α_init || (δ >= 1.0 && α_bound <= α_init)
        return 0.99 * α_bound
    else
        return α_init
    end
end

@inline function _compute_positivity_step_limit(
        U::AbstractMatrix{T},
        ΔU::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        max_rel_change::Float64,
        α_init::Float64,
        comm::MPI.Comm = MPI.COMM_NULL
)::Float64 where {T}
    return _compute_positivity_step_limit(
        U, ΔU, disc.n_owned, disc.gas, max_rel_change, α_init, comm
    )
end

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

function _compute_ptc_and_steady_norms(
        R_try::AbstractMatrix{T},
        ΔU::AbstractMatrix{T},
        Δτ::AbstractVector{T},
        volumes::AbstractVector{T},
        α::Float64,
        n_owned::Int,
        comm::MPI.Comm = MPI.COMM_NULL,
        reduce_buf::Union{Nothing, Vector{Float64}} = nothing
)::Tuple{Float64, Float64, SVector{5, Float64}} where {T}
    sr1 = 0.0
    sr2 = 0.0
    sr3 = 0.0
    sr4 = 0.0
    sr5 = 0.0
    sg = 0.0
    @inbounds for i in 1:n_owned
        coeff = α * Float64(volumes[i]) / Float64(Δτ[i])
        r1 = Float64(R_try[1, i])
        r2 = Float64(R_try[2, i])
        r3 = Float64(R_try[3, i])
        r4 = Float64(R_try[4, i])
        r5 = Float64(R_try[5, i])
        sr1 += r1 * r1
        sr2 += r2 * r2
        sr3 += r3 * r3
        sr4 += r4 * r4
        sr5 += r5 * r5
        g1 = coeff * Float64(ΔU[1, i]) + r1
        g2 = coeff * Float64(ΔU[2, i]) + r2
        g3 = coeff * Float64(ΔU[3, i]) + r3
        g4 = coeff * Float64(ΔU[4, i]) + r4
        g5 = coeff * Float64(ΔU[5, i]) + r5
        sg += g1 * g1 + g2 * g2 + g3 * g3 + g4 * g4 + g5 * g5
    end
    if comm == MPI.COMM_NULL
        eq_norms = SVector{5, Float64}(
            sqrt(sr1), sqrt(sr2), sqrt(sr3), sqrt(sr4), sqrt(sr5))
        norm_R = sqrt(sr1 + sr2 + sr3 + sr4 + sr5)
        return sqrt(sg), norm_R, eq_norms
    end
    buf = reduce_buf === nothing ? Vector{Float64}(undef, 6) : reduce_buf
    @inbounds begin
        buf[1] = sr1
        buf[2] = sr2
        buf[3] = sr3
        buf[4] = sr4
        buf[5] = sr5
        buf[6] = sg
    end
    MPI.Allreduce!(buf, +, comm)
    @inbounds begin
        eq_norms = SVector{5, Float64}(
            sqrt(buf[1]), sqrt(buf[2]), sqrt(buf[3]), sqrt(buf[4]), sqrt(buf[5])
        )
        norm_R = sqrt(buf[1] + buf[2] + buf[3] + buf[4] + buf[5])
        return sqrt(buf[6]), norm_R, eq_norms
    end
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
        return LineSearchResult(false, 0.0, 0, Inf, zero_eq, false)
    end

    ϕ0 = 0.5 * norm_R_curr * norm_R_curr
    dϕ0 = -2.0 * ϕ0
    prev_α = NaN
    prev_ϕ = NaN
    used_quadratic = false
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
                return LineSearchResult(
                    true, α, n_evals, norm_R_try, eq_try, used_quadratic)
            end

            ϕ_curr = 0.5 * norm_G * norm_G
            α_next = if ls.use_quadratic_model
                p_step = _polynomial_backtrack_step(
                    α, ϕ_curr, ϕ0, dϕ0, ls.σ_min, ls.σ_max;
                    α_prev = prev_α, ϕ_prev = prev_ϕ
                )
                if p_step !== nothing
                    used_quadratic = true
                    p_step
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

    return LineSearchResult(false, 0.0, n_evals, Inf, zero_eq, used_quadratic)
end

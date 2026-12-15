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
    _compute_ptc_and_steady_norms(
        R_try, ΔU, Δτ, volumes, α, n_owned, comm = MPI.COMM_NULL, reduce_buf = nothing
    ) -> Tuple{Float64, Float64, SVector{5, Float64}}

Compute both the PTC nonlinear residual norm `||G_k(U_k + α ΔU)||_2` and steady residual
norms `(||R(U_try)||_2, eq_norms)` in a single zero-allocation sweep over `1:n_owned`.
"""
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

"""
    limiter_phi(limiter::AbstractLimiter, Δp::T, Δm::T, ϵ_param::T) -> T

Evaluate the scalar slope limiter factor `ϕ ∈ [0, 1]` for allowed excursion `Δp`
and reconstructed face increment `Δm`.
"""
@inline function limiter_phi(lim::AbstractLimiter, ::T, ::T, ::T) where {T}
    error("Limiter $(typeof(lim)) is not implemented yet.")
end

@inline function _limiter_eps_param(lim::AbstractLimiter, ::T) where {T}
    error("Limiter $(typeof(lim)) is not implemented yet.")
end

@inline limiter_phi(::NoLimiter, ::T, ::T, ::T) where {T} = one(T)
@inline _limiter_eps_param(::NoLimiter, ::T) where {T} = zero(T)

"""
    compute_limiters!(
        Ψ::AbstractMatrix{T},
        W_min::AbstractMatrix{T},
        W_max::AbstractMatrix{T},
        W::AbstractMatrix{T},
        ∇W::Array{T, 3},
        ops::WLSQOperators{T},
        geom_nd::DualGeometry{T},
        limiter::AbstractLimiter,
    )

Compute nodal slope limiters `Ψ` (`5 × n_local`) on all `owned` nodes (`1:ops.n_owned`)
using exact 1-ring neighbor extrema `W_min`, `W_max` of primitive variables `W`.
"""
function compute_limiters!(
        Ψ::AbstractMatrix{T},
        W_min::AbstractMatrix{T},
        W_max::AbstractMatrix{T},
        W::AbstractMatrix{T},
        ::Array{T, 3},
        ops::WLSQOperators{T},
        ::DualGeometry{T},
        ::NoLimiter
) where {T}
    @inbounds for i in 1:(ops.n_owned), q in 1:5

        W_min[q, i] = W[q, i]
        W_max[q, i] = W[q, i]
        Ψ[q, i] = one(T)
    end
    return Ψ
end

function compute_limiters!(
        Ψ::AbstractMatrix{T},
        W_min::AbstractMatrix{T},
        W_max::AbstractMatrix{T},
        W::AbstractMatrix{T},
        ∇W::Array{T, 3},
        ops::WLSQOperators{T},
        geom_nd::DualGeometry{T},
        limiter::AbstractLimiter
) where {T}
    coords = geom_nd.coords
    vols = geom_nd.volumes
    six_over_pi = T(6) / T(pi)
    half = T(0.5)

    @inbounds for i in 1:(ops.n_owned)
        pos_start = ops.offsets[i]
        pos_end = ops.offsets[i + 1] - 1

        # 1. Compute 1-ring extrema W_min, W_max per primitive variable.
        for q in 1:5
            wi = W[q, i]
            wmin = wi
            wmax = wi
            for pos in pos_start:pos_end
                wj = W[q, ops.neighbors[pos]]
                wmin = min(wmin, wj)
                wmax = max(wmax, wj)
            end
            W_min[q, i] = wmin
            W_max[q, i] = wmax
            Ψ[q, i] = one(T)
        end

        # 2. Compute nodal mesh size Δx_i = (6 V_i / π)^(1/3) and limiter threshold.
        Δx = cbrt(six_over_pi * vols[i])
        ϵ_param = _limiter_eps_param(limiter, Δx)
        xi1, xi2, xi3 = coords[1, i], coords[2, i], coords[3, i]

        # 3. Take minimum limiter ratio across all incident edge midpoints.
        for pos in pos_start:pos_end
            j = ops.neighbors[pos]
            dx = half * (coords[1, j] - xi1)
            dy = half * (coords[2, j] - xi2)
            dz = half * (coords[3, j] - xi3)
            for q in 1:5
                Δm = ∇W[1, q, i] * dx + ∇W[2, q, i] * dy + ∇W[3, q, i] * dz
                Δp = Δm >= zero(T) ? (W_max[q, i] - W[q, i]) : (W_min[q, i] - W[q, i])
                ϕ = limiter_phi(limiter, Δp, Δm, ϵ_param)
                Ψ[q, i] = min(Ψ[q, i], ϕ)
            end
        end
    end
    return Ψ
end

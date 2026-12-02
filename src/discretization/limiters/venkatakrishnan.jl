@inline function limiter_phi(::VenkatakrishnanLimiter, Δp::T, Δm::T, ϵ2::T) where {T}
    # Venkatakrishnan modified limiter (Eq. 5.4), capped at 1 when a >= 2b.
    a = abs(Δp)
    b = abs(Δm)
    a >= T(2) * b && return one(T)
    a2_eps = a^2 + ϵ2
    return (a2_eps + T(2) * a * b) / (a2_eps + T(2) * b^2 + a * b)
end

@inline function _limiter_eps_param(lim::VenkatakrishnanLimiter, Δx::T)::T where {T}
    return max((T(lim.K) * Δx)^3, T(lim.ϵ_floor))
end

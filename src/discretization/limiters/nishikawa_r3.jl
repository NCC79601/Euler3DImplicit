@inline function limiter_phi(::NishikawaR3Limiter, Δp::T, Δm::T, ϵ3::T) where {T}
    # Nishikawa (2022) R3 limiter (Eq. 5.5-5.7, p = 3): C^1 smooth at a = 2b.
    a = abs(Δp)
    b = abs(Δm)
    a > T(2) * b && return one(T)
    a3_eps = a^3 + ϵ3
    S3 = T(4) * b^2
    return (a3_eps + a * S3) / (a3_eps + b * (a^2 + S3))
end

@inline function _limiter_eps_param(lim::NishikawaR3Limiter, Δx::T)::T where {T}
    return max((T(lim.K) * Δx)^4, T(lim.ϵ_floor))
end

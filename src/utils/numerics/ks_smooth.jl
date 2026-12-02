"""
    ks_max(vals::AbstractVector{T}, ρ::T=T(50)) -> T

Smooth Kreisselmeier-Steinhauser upper-bound approximation of `maximum(vals)`.
Note: satisfies `maximum(vals) <= ks_max(vals, ρ) <= maximum(vals) + log(N) / ρ`.
"""
@inline function ks_max(vals::AbstractVector{T}, ρ::T = T(50)) where {T <: AbstractFloat}
    m = maximum(vals)
    acc = zero(T)
    @inbounds for x in vals
        acc += exp(ρ * (x - m))
    end
    return m + log(acc) / ρ
end

"""
    ks_min(vals::AbstractVector{T}, ρ::T=T(50)) -> T

Smooth Kreisselmeier-Steinhauser lower-bound approximation of `minimum(vals)`.
Note: satisfies `minimum(vals) - log(N) / ρ <= ks_min(vals, ρ) <= minimum(vals)`.
"""
@inline function ks_min(vals::AbstractVector{T}, ρ::T = T(50)) where {T <: AbstractFloat}
    m = minimum(vals)
    acc = zero(T)
    @inbounds for x in vals
        acc += exp(-ρ * (x - m))
    end
    return m - log(acc) / ρ
end

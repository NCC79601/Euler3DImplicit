"""
    GasProperties

Calorically perfect ideal gas thermodynamic constants.
"""
struct GasProperties
    γ::Float64
    R::Float64
    γm1::Float64
    inv_γm1::Float64
    cp::Float64
end

function GasProperties(γ::Float64, R::Float64)
    γm1 = γ - 1.0
    inv_γm1 = 1.0 / γm1
    cp = γ * R * inv_γm1
    return GasProperties(γ, R, γm1, inv_γm1, cp)
end

GasProperties(fluid::IdealAir) = GasProperties(fluid.γ, fluid.R)

"""
    pressure(U::SVector{5, T}, gas::GasProperties) -> T

Compute static pressure from conservative variables `U = (ρ, ρu, ρv, ρw, ρE)ᵀ`.
"""
@inline function pressure(U::SVector{5, T}, gas::GasProperties) where {T}
    ρ = U[1]
    inv_ρ = one(T) / ρ
    ke = T(0.5) * inv_ρ * (U[2]^2 + U[3]^2 + U[4]^2)
    return gas.γm1 * (U[5] - ke)
end

"""
    sound_speed(W::SVector{5, T}, gas::GasProperties) -> T

Compute speed of sound from primitive variables `W = (ρ, u, v, w, p)ᵀ`.
"""
@inline function sound_speed(W::SVector{5, T}, gas::GasProperties) where {T}
    return sqrt(gas.γ * W[5] / W[1])
end

"""
    total_energy(W::SVector{5, T}, gas::GasProperties) -> T

Compute total energy per unit volume `ρE` from primitive variables `W`.
"""
@inline function total_energy(W::SVector{5, T}, gas::GasProperties) where {T}
    ρ, u, v, w, p = W[1], W[2], W[3], W[4], W[5]
    return p * gas.inv_γm1 + T(0.5) * ρ * (u^2 + v^2 + w^2)
end

"""
    total_enthalpy(W::SVector{5, T}, gas::GasProperties) -> T

Compute specific total enthalpy `H = (ρE + p) / ρ` from primitive variables `W`.
"""
@inline function total_enthalpy(W::SVector{5, T}, gas::GasProperties) where {T}
    ρ, u, v, w, p = W[1], W[2], W[3], W[4], W[5]
    return gas.γ * gas.inv_γm1 * (p / ρ) + T(0.5) * (u^2 + v^2 + w^2)
end

"""
    conservative_to_primitive(U::SVector{5, T}, gas::GasProperties) -> SVector{5, T}

Convert conservative state `U = (ρ, ρu, ρv, ρw, ρE)ᵀ` to primitive state
`W = (ρ, u, v, w, p)ᵀ` (Toro convention).
"""
@inline function conservative_to_primitive(U::SVector{5, T}, gas::GasProperties) where {T}
    ρ = U[1]
    inv_ρ = one(T) / ρ
    u = U[2] * inv_ρ
    v = U[3] * inv_ρ
    w = U[4] * inv_ρ
    p = gas.γm1 * (U[5] - T(0.5) * ρ * (u^2 + v^2 + w^2))
    return SVector{5, T}(ρ, u, v, w, p)
end

"""
    primitive_to_conservative(W::SVector{5, T}, gas::GasProperties) -> SVector{5, T}

Convert primitive state `W = (ρ, u, v, w, p)ᵀ` to conservative state
`U = (ρ, ρu, ρv, ρw, ρE)ᵀ` (Toro convention).
"""
@inline function primitive_to_conservative(W::SVector{5, T}, gas::GasProperties) where {T}
    ρ, u, v, w, p = W[1], W[2], W[3], W[4], W[5]
    ρE = p * gas.inv_γm1 + T(0.5) * ρ * (u^2 + v^2 + w^2)
    return SVector{5, T}(ρ, ρ * u, ρ * v, ρ * w, ρE)
end

"""
    conservative_to_primitive!(W::AbstractMatrix{T}, U::AbstractMatrix{T}, gas::GasProperties)

Convert all columns of conservative state matrix `U` (`5 × n`) into `W` (`5 × n`).
"""
function conservative_to_primitive!(
        W::AbstractMatrix{T},
        U::AbstractMatrix{T},
        gas::GasProperties
) where {T}
    n = size(U, 2)
    @inbounds for i in 1:n
        Ui = SVector{5, T}(U[1, i], U[2, i], U[3, i], U[4, i], U[5, i])
        Wi = conservative_to_primitive(Ui, gas)
        W[1, i] = Wi[1]
        W[2, i] = Wi[2]
        W[3, i] = Wi[3]
        W[4, i] = Wi[4]
        W[5, i] = Wi[5]
    end
    return W
end

"""
    primitive_to_conservative!(U::AbstractMatrix{T}, W::AbstractMatrix{T}, gas::GasProperties)

Convert all columns of primitive state matrix `W` (`5 × n`) into `U` (`5 × n`).
"""
function primitive_to_conservative!(
        U::AbstractMatrix{T},
        W::AbstractMatrix{T},
        gas::GasProperties
) where {T}
    n = size(W, 2)
    @inbounds for i in 1:n
        Wi = SVector{5, T}(W[1, i], W[2, i], W[3, i], W[4, i], W[5, i])
        Ui = primitive_to_conservative(Wi, gas)
        U[1, i] = Ui[1]
        U[2, i] = Ui[2]
        U[3, i] = Ui[3]
        U[4, i] = Ui[4]
        U[5, i] = Ui[5]
    end
    return U
end

@inline function _load_state(A::AbstractMatrix{T}, i::Int)::SVector{5, T} where {T}
    @inbounds return SVector{5, T}(A[1, i], A[2, i], A[3, i], A[4, i], A[5, i])
end

@inline function _load_primitive(
        U::AbstractMatrix{T},
        i::Int,
        gas::GasProperties
)::SVector{5, T} where {T}
    return conservative_to_primitive(_load_state(U, i), gas)
end

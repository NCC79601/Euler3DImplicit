"""
    euler_physical_flux(W::SVector{5, T}, S::SVector{3, T}, gas::GasProperties) -> SVector{5, T}

Evaluate the 3D inviscid Euler convective flux `F(W) ⋅ S` integrated over directed area `S`.
"""
@inline function euler_physical_flux(
        W::SVector{5, T},
        S::SVector{3, T},
        gas::GasProperties
) where {T}
    ρ, u, v, w, p = W[1], W[2], W[3], W[4], W[5]
    qn = u * S[1] + v * S[2] + w * S[3]
    ρqn = ρ * qn
    ρH = p * gas.γ * gas.inv_γm1 + T(0.5) * ρ * (u^2 + v^2 + w^2)
    return SVector{5, T}(
        ρqn,
        ρqn * u + p * S[1],
        ρqn * v + p * S[2],
        ρqn * w + p * S[3],
        ρH * qn
    )
end

@inline function _hllc_star_flux(
        W::SVector{5, T},
        n::SVector{3, T},
        q::T,
        S_k::T,
        S_star::T,
        gas::GasProperties
) where {T}
    ρ, u, v, w, p = W[1], W[2], W[3], W[4], W[5]
    U = primitive_to_conservative(W, gas)
    F_phys = euler_physical_flux(W, n, gas)
    factor = ρ * (S_k - q) / (S_k - S_star)
    dq = S_star - q
    E = U[5] / ρ
    U_star = SVector{5, T}(
        factor,
        factor * (u + dq * n[1]),
        factor * (v + dq * n[2]),
        factor * (w + dq * n[3]),
        factor * (E + dq * (S_star + p / (ρ * (S_k - q))))
    )
    return F_phys + S_k * (U_star - U)
end

"""
    compute_flux(
        flux::AbstractFlux,
        W_L::SVector{5, T},
        W_R::SVector{5, T},
        S::SVector{3, T},
        gas::GasProperties,
    ) -> SVector{5, T}

Compute the numerical interface flux across directed area vector `S` (pointing `L → R`)
from left and right primitive states `W_L, W_R`.
"""
function compute_flux end

@inline function compute_flux(
        ::HLLCFlux,
        W_L::SVector{5, T},
        W_R::SVector{5, T},
        S::SVector{3, T},
        gas::GasProperties
) where {T}
    area = norm(S)
    area <= zero(T) && return zero(SVector{5, T})
    n = S / area

    ρL, uL, vL, wL, pL = W_L[1], W_L[2], W_L[3], W_L[4], W_L[5]
    ρR, uR, vR, wR, pR = W_R[1], W_R[2], W_R[3], W_R[4], W_R[5]

    qL = uL * n[1] + vL * n[2] + wL * n[3]
    qR = uR * n[1] + vR * n[2] + wR * n[3]
    aL = sqrt(gas.γ * pL / ρL)
    aR = sqrt(gas.γ * pR / ρR)

    # Roe-averaged estimates for Einfeldt-Batten wave speeds.
    rL = sqrt(ρL)
    rR = sqrt(ρR)
    inv_r = one(T) / (rL + rR)
    u_roe = (rL * uL + rR * uR) * inv_r
    v_roe = (rL * vL + rR * vR) * inv_r
    w_roe = (rL * wL + rR * wR) * inv_r
    q_roe = u_roe * n[1] + v_roe * n[2] + w_roe * n[3]

    HL = total_enthalpy(W_L, gas)
    HR = total_enthalpy(W_R, gas)
    H_roe = (rL * HL + rR * HR) * inv_r
    a_roe2 = max(gas.γm1 * (H_roe - T(0.5) * (u_roe^2 + v_roe^2 + w_roe^2)), T(1.0e-16))
    a_roe = sqrt(a_roe2)

    SL = min(qL - aL, q_roe - a_roe)
    SR = max(qR + aR, q_roe + a_roe)

    SL >= zero(T) && return area * euler_physical_flux(W_L, n, gas)
    SR <= zero(T) && return area * euler_physical_flux(W_R, n, gas)

    denom = ρL * (SL - qL) - ρR * (SR - qR)
    S_star = (pR - pL + ρL * qL * (SL - qL) - ρR * qR * (SR - qR)) / denom

    flux_n = if S_star >= zero(T)
        _hllc_star_flux(W_L, n, qL, SL, S_star, gas)
    else
        _hllc_star_flux(W_R, n, qR, SR, S_star, gas)
    end
    return area * flux_n
end

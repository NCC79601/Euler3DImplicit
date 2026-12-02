"""
    compute_local_timestep!(
        Δτ::AbstractVector{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        cfl::T,
    ) -> AbstractVector{T}

Compute local pseudo-time steps `Δτ` (`1:disc.n_owned`) using Blazek Method 2
coordinate-projected spectral radii:

    λ_i = (|u_i| + a_i) ΔŜ_i^x + (|v_i| + a_i) ΔŜ_i^y + (|w_i| + a_i) ΔŜ_i^z
    Δτ_i = cfl * V_i / λ_i
"""
function compute_local_timestep!(
        Δτ::AbstractVector{T},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        cfl::T
) where {T}
    n_owned = disc.n_owned
    vols = disc.geom.volumes
    proj = disc.proj_areas
    gas = disc.gas

    @inbounds for i in 1:n_owned
        Ui = SVector{5, T}(U[1, i], U[2, i], U[3, i], U[4, i], U[5, i])
        Wi = conservative_to_primitive(Ui, gas)
        a = sound_speed(Wi, gas)
        λ = (abs(Wi[2]) + a) * proj[1, i] +
            (abs(Wi[3]) + a) * proj[2, i] +
            (abs(Wi[4]) + a) * proj[3, i]
        Δτ[i] = cfl * vols[i] / max(λ, T(1.0e-30))
    end
    return Δτ
end

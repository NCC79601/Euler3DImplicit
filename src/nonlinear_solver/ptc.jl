"""
    initial_cfl(ptc::AbstractPTCConfig) -> Float64

Return the initial CFL number specified by pseudo-transient continuation config `ptc`.
"""
function initial_cfl(ptc::AbstractPTCConfig)::Float64
    error("`initial_cfl` is not implemented for PTC strategy $(typeof(ptc)).")
end

@inline initial_cfl(ptc::SwitchedEvolutionRelaxationConfig)::Float64 = ptc.cfl_init

"""
    update_cfl(
        ptc::AbstractPTCConfig,
        cfl::Float64,
        norm_R::Float64,
        norm_R_prev::Float64;
        α::Float64 = 1.0,
        α_init::Float64 = 1.0,
    ) -> Float64

Advance the CFL number according to the configured PTC schedule and line-search step size `α`.
"""
function update_cfl(
        ptc::AbstractPTCConfig,
        ::Float64,
        ::Float64,
        ::Float64;
        α::Float64 = 1.0,
        α_init::Float64 = 1.0
)::Float64
    error("`update_cfl` is not implemented for PTC strategy $(typeof(ptc)).")
end

@inline function update_cfl(
        ptc::SwitchedEvolutionRelaxationConfig,
        cfl::Float64,
        norm_R::Float64,
        norm_R_prev::Float64;
        α::Float64 = 1.0,
        α_init::Float64 = 1.0
)::Float64
    if α < 0.25 * α_init
        return shrink_cfl(ptc, cfl)
    elseif α < α_init
        return clamp(cfl, ptc.cfl_min, ptc.cfl_max)
    end
    if !(isfinite(norm_R) && isfinite(norm_R_prev)) || norm_R <= 0.0 || norm_R_prev <= 0.0
        return clamp(cfl, ptc.cfl_min, ptc.cfl_max)
    end
    raw_factor = (norm_R_prev / norm_R)^ptc.β
    # Preserve pure SER backoff when min_growth_factor == 1.0; apply Constrained-PTC
    # multiplicative progression on full accepted steps when min_growth_factor > 1.0.
    eff_factor = ptc.min_growth_factor > 1.0 ?
                 max(raw_factor, ptc.min_growth_factor) : raw_factor
    factor = min(eff_factor, ptc.max_growth_factor)
    return clamp(cfl * factor, ptc.cfl_min, ptc.cfl_max)
end

"""
    shrink_cfl(ptc::AbstractPTCConfig, cfl::Float64) -> Float64

Back off the CFL number after a failed line search or stalled linear solve.
"""
function shrink_cfl(ptc::AbstractPTCConfig, ::Float64)::Float64
    error("`shrink_cfl` is not implemented for PTC strategy $(typeof(ptc)).")
end

@inline function shrink_cfl(ptc::SwitchedEvolutionRelaxationConfig, cfl::Float64)::Float64
    return max(ptc.cfl_min, cfl * ptc.shrink_on_failure)
end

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
        Wi = _load_primitive(U, i, gas)
        a = sound_speed(Wi, gas)
        λ = (abs(Wi[2]) + a) * proj[1, i] +
            (abs(Wi[3]) + a) * proj[2, i] +
            (abs(Wi[4]) + a) * proj[3, i]
        Δτ[i] = cfl * vols[i] / max(λ, T(1.0e-30))
    end
    return Δτ
end

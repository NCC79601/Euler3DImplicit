"""
    compute_forcing_term(
        crit::AbstractConvergenceCriterion,
        norm_R::Float64,
        norm_R_prev::Float64,
        η_prev::Float64;
        nl_abs_tol::Float64 = 0.0,
    ) -> Float64

Compute the inexact-Newton Krylov relative tolerance `η_k` from `crit` following
Eisenstat & Walker (1996, Choice 2) and Kelley (2003, p. 63), including the
final-iteration oversolving floor `0.5 * nl_abs_tol / norm_R`.
"""
function compute_forcing_term(
        crit::ConstRelativeResidualDrop,
        ::Float64,
        ::Float64,
        ::Float64;
        nl_abs_tol::Float64 = 0.0
)::Float64
    return crit.value
end

function compute_forcing_term(
        crit::EisenstatWalkerCriterion,
        norm_R::Float64,
        norm_R_prev::Float64,
        η_prev::Float64;
        nl_abs_tol::Float64 = 0.0
)::Float64
    η_safe = if norm_R_prev <= 0.0 || !isfinite(norm_R_prev) || η_prev <= 0.0
        crit.η_init
    else
        η_raw = crit.γ_ew * (norm_R / norm_R_prev)^crit.α_ew
        # Eisenstat-Walker Choice 2 safeguard preventing overly sharp forcing drops.
        η_guard = crit.γ_ew * η_prev^crit.α_ew
        η_cand = η_guard > 0.1 ? max(η_raw, η_guard) : η_raw
        min(crit.η_max, η_cand)
    end
    # Kelley (2003, p. 63) final-iteration floor to prevent oversolving near convergence.
    η_floor = (nl_abs_tol > 0.0 && norm_R > 0.0 && isfinite(norm_R)) ?
              0.5 * nl_abs_tol / norm_R : crit.η_min
    return min(crit.η_max, max(η_safe, max(η_floor, crit.η_min)))
end

function compute_forcing_term(
        crit::AbstractConvergenceCriterion,
        ::Float64,
        ::Float64,
        ::Float64;
        nl_abs_tol::Float64 = 0.0
)::Float64
    error("Linear convergence criterion $(typeof(crit)) is not implemented yet.")
end

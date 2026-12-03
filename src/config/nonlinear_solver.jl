"""
    SwitchedEvolutionRelaxationConfig <: AbstractPTCConfig

Switched Evolution Relaxation (SER) pseudo-time-step CFL evolution parameters.
"""
struct SwitchedEvolutionRelaxationConfig <: AbstractPTCConfig
    cfl_init::Float64
    cfl_min::Float64
    cfl_max::Float64
    β::Float64
    shrink_on_failure::Float64
    max_growth_factor::Float64
end

config_name(::Type{SwitchedEvolutionRelaxationConfig}) = "switched_evolution_relaxation"

function from_config(::Type{SwitchedEvolutionRelaxationConfig}, dict::AbstractDict)
    cfl_init = parse_float(get(dict, "CFL_init", 0.5), "solver.nonlinear_solver.ptc.CFL_init")
    default_min = min(0.1, cfl_init)
    cfl_min = haskey(dict, "CFL_min") && dict["CFL_min"] !== nothing ?
              parse_float(dict["CFL_min"], "solver.nonlinear_solver.ptc.CFL_min") :
              default_min
    cfl_max = parse_float(get(dict, "CFL_max", 1.0e6), "solver.nonlinear_solver.ptc.CFL_max")
    β = parse_float(get(dict, "beta", 1.0), "solver.nonlinear_solver.ptc.beta")
    shrink_on_failure = parse_float(
        get(dict, "shrink_on_failure", 0.5),
        "solver.nonlinear_solver.ptc.shrink_on_failure"
    )
    max_growth_factor = parse_float(
        get(dict, "max_growth_factor", 10.0),
        "solver.nonlinear_solver.ptc.max_growth_factor"
    )
    return SwitchedEvolutionRelaxationConfig(
        cfl_init,
        cfl_min,
        cfl_max,
        β,
        shrink_on_failure,
        max_growth_factor
    )
end

"""
    BacktrackingLineSearchConfig <: AbstractLineSearchConfig

Positivity-preserving backtracking line search with optional Kelley 3-point
quadratic step prediction and early-PTC residual rise allowance.
"""
struct BacktrackingLineSearchConfig <: AbstractLineSearchConfig
    α_init::Float64
    α_min::Float64
    shrink::Float64
    max_steps::Int
    c1::Float64
    μ_rise::Float64
    cfl_rise_threshold::Float64
    max_rise_iter::Int
    use_quadratic_model::Bool
    σ_min::Float64
    σ_max::Float64
end

function BacktrackingLineSearchConfig(
        α_init::Float64,
        α_min::Float64,
        shrink::Float64,
        max_steps::Int
)
    return BacktrackingLineSearchConfig(
        α_init,
        α_min,
        shrink,
        max_steps,
        1.0e-4,
        1.5,
        10.0,
        10,
        true,
        0.1,
        0.5
    )
end

config_name(::Type{BacktrackingLineSearchConfig}) = "backtracking"

function from_config(::Type{BacktrackingLineSearchConfig}, dict::AbstractDict)
    α_init = parse_float(get(dict, "alpha_init", 1.0), "line_search.alpha_init")
    α_min = parse_float(get(dict, "alpha_min", 1.0e-4), "line_search.alpha_min")
    shrink = parse_float(get(dict, "shrink", 0.5), "line_search.shrink")
    max_steps = parse_int(get(dict, "max_steps", 10), "line_search.max_steps")
    c1 = parse_float(get(dict, "c1", 1.0e-4), "line_search.c1")
    μ_rise = parse_float(get(dict, "mu_rise", 1.5), "line_search.mu_rise")
    cfl_rise_threshold = parse_float(
        get(dict, "cfl_rise_threshold", 10.0), "line_search.cfl_rise_threshold"
    )
    max_rise_iter = parse_int(get(dict, "max_rise_iter", 10), "line_search.max_rise_iter")
    use_quadratic_model = _parse_bool(
        get(dict, "use_quadratic_model", true), "line_search.use_quadratic_model"
    )
    raw_sg = get(dict, "quadratic_safeguard", [0.1, 0.5])
    if !(raw_sg isa AbstractVector) || length(raw_sg) != 2
        throw(ConfigError("Expected a 2-element vector for `line_search.quadratic_safeguard`."))
    end
    σ_min = parse_float(raw_sg[1], "line_search.quadratic_safeguard[1]")
    σ_max = parse_float(raw_sg[2], "line_search.quadratic_safeguard[2]")
    return BacktrackingLineSearchConfig(
        α_init,
        α_min,
        shrink,
        max_steps,
        c1,
        μ_rise,
        cfl_rise_threshold,
        max_rise_iter,
        use_quadratic_model,
        σ_min,
        σ_max
    )
end

"""
    NoLagging <: AbstractPreconditionerLagging

Rebuild and refactorize the preconditioner at every nonlinear step.
"""
struct NoLagging <: AbstractPreconditionerLagging end

config_name(::Type{NoLagging}) = "none"
from_config(::Type{NoLagging}, ::AbstractDict) = NoLagging()

"""
    FixedIntervalLagging <: AbstractPreconditionerLagging

Rebuild and refactorize the preconditioner every `interval` nonlinear iterations.
"""
struct FixedIntervalLagging <: AbstractPreconditionerLagging
    interval::Int
end

config_name(::Type{FixedIntervalLagging}) = "fixed_interval"

function from_config(::Type{FixedIntervalLagging}, dict::AbstractDict)
    interval = parse_int(get(dict, "interval", 5), "preconditioner_lagging.interval")
    return FixedIntervalLagging(interval)
end

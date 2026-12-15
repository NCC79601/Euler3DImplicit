"""
    SwitchedEvolutionRelaxationConfig <: AbstractPTCConfig

Switched Evolution Relaxation (SER) / Constrained-PTC pseudo-time-step CFL evolution
parameters. Setting `min_growth_factor == 1.0` (default) recovers pure Kelley-Keyes SER;
setting `min_growth_factor > 1.0` (e.g., `1.4`) enables Constrained-PTC / ADflow ANK
multiplicative CFL progression on accepted full steps (`α == α_init`).
"""
Base.@kwdef struct SwitchedEvolutionRelaxationConfig <: AbstractPTCConfig
    cfl_init::Float64 = 0.5
    cfl_min::Float64 = min(0.1, cfl_init)
    cfl_max::Float64 = 1.0e6
    β::Float64 = 1.0
    shrink_on_failure::Float64 = 0.5
    max_growth_factor::Float64 = 10.0
    min_growth_factor::Float64 = 1.0
end

config_name(::Type{SwitchedEvolutionRelaxationConfig}) = "switched_evolution_relaxation"

function from_config(
        ::Type{SwitchedEvolutionRelaxationConfig},
        dict::AbstractDict;
        ctx::AbstractString = "solver.nonlinear_solver.ptc"
)
    cfl_init = optional_float(dict, "CFL_init", 0.5, "$ctx.CFL_init")
    cfl_min = optional_float(dict, "CFL_min", min(0.1, cfl_init), "$ctx.CFL_min")
    cfl_max = optional_float(dict, "CFL_max", 1.0e6, "$ctx.CFL_max")
    β = optional_float(dict, "beta", 1.0, "$ctx.beta")
    shrink_on_failure = optional_float(
        dict, "shrink_on_failure", 0.5, "$ctx.shrink_on_failure"
    )
    max_growth_factor = optional_float(
        dict, "max_growth_factor", 10.0, "$ctx.max_growth_factor"
    )
    min_growth_factor = optional_float(
        dict, "min_growth_factor", 1.0, "$ctx.min_growth_factor"
    )
    return SwitchedEvolutionRelaxationConfig(
        cfl_init,
        cfl_min,
        cfl_max,
        β,
        shrink_on_failure,
        max_growth_factor,
        min_growth_factor
    )
end

function validate_component(
        ptc::SwitchedEvolutionRelaxationConfig,
        ctx::AbstractString = "solver.nonlinear_solver.ptc"
)
    ptc.cfl_init > 0.0 || throw(ConfigError("`$ctx.CFL_init` must be > 0."))
    ptc.cfl_min > 0.0 || throw(ConfigError("`$ctx.CFL_min` must be > 0."))
    ptc.cfl_max >= ptc.cfl_min ||
        throw(ConfigError("`$ctx.CFL_max` must be >= `$ctx.CFL_min`."))
    ptc.β > 0.0 || throw(ConfigError("`$ctx.beta` must be > 0."))
    0.0 < ptc.shrink_on_failure < 1.0 ||
        throw(ConfigError("`$ctx.shrink_on_failure` must be in (0, 1)."))
    ptc.max_growth_factor >= 1.0 ||
        throw(ConfigError("`$ctx.max_growth_factor` must be >= 1."))
    1.0 <= ptc.min_growth_factor <= ptc.max_growth_factor ||
        throw(ConfigError("`$ctx.min_growth_factor` must satisfy 1 <= min_growth_factor <= max_growth_factor."))
    return nothing
end

"""
    BacktrackingLineSearchConfig <: AbstractLineSearchConfig

Monotone Armijo backtracking line search on the PTC nonlinear residual with analytical
positivity/relative-change step limiting and optional 2-point quadratic / 3-point cubic
polynomial step prediction.
"""
Base.@kwdef struct BacktrackingLineSearchConfig <: AbstractLineSearchConfig
    α_init::Float64 = 1.0
    α_min::Float64 = 1.0e-4
    shrink::Float64 = 0.5
    max_steps::Int = 10
    c1::Float64 = 1.0e-4
    max_rel_change::Float64 = 0.5
    use_quadratic_model::Bool = true
    σ_min::Float64 = 0.1
    σ_max::Float64 = 0.5
end

config_name(::Type{BacktrackingLineSearchConfig}) = "backtracking"

function from_config(::Type{BacktrackingLineSearchConfig}, dict::AbstractDict)
    α_init = optional_float(dict, "alpha_init", 1.0, "line_search.alpha_init")
    α_min = optional_float(dict, "alpha_min", 1.0e-4, "line_search.alpha_min")
    shrink = optional_float(dict, "shrink", 0.5, "line_search.shrink")
    max_steps = optional_int(dict, "max_steps", 10, "line_search.max_steps")
    c1 = optional_float(dict, "c1", 1.0e-4, "line_search.c1")
    max_rel_change = optional_float(
        dict, "max_rel_change", 0.5, "line_search.max_rel_change"
    )
    use_quadratic_model = optional_bool(
        dict, "use_quadratic_model", true, "line_search.use_quadratic_model"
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
        max_rel_change,
        use_quadratic_model,
        σ_min,
        σ_max
    )
end

function validate_component(ls::BacktrackingLineSearchConfig, ::AbstractString = "")
    0.0 < ls.α_min <= ls.α_init <= 1.0 ||
        throw(ConfigError("`line_search` must satisfy 0 < alpha_min <= alpha_init <= 1."))
    0.0 < ls.shrink < 1.0 ||
        throw(ConfigError("`line_search.shrink` must be in (0, 1)."))
    ls.max_steps >= 1 || throw(ConfigError("`line_search.max_steps` must be >= 1."))
    0.0 <= ls.c1 < 1.0 || throw(ConfigError("`line_search.c1` must be in [0, 1)."))
    0.0 < ls.max_rel_change <= 1.0 ||
        throw(ConfigError("`line_search.max_rel_change` must be in (0, 1]."))
    0.0 < ls.σ_min <= ls.σ_max < 1.0 ||
        throw(ConfigError("`line_search.quadratic_safeguard` must satisfy 0 < sigma_min <= sigma_max < 1."))
    return nothing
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
    interval = optional_int(dict, "interval", 5, "preconditioner_lagging.interval")
    return FixedIntervalLagging(interval)
end

function validate_component(lag::FixedIntervalLagging, ::AbstractString = "")
    lag.interval >= 1 ||
        throw(ConfigError("`preconditioner_lagging.interval` must be >= 1."))
    return nothing
end

"""
    AdaptiveLagging <: AbstractPreconditionerLagging

Rebuild and refactorize the preconditioner dynamically when GMRES iterations degrade,
CFL shifts significantly, line search shrinks strongly, or `max_interval` is reached.
"""
struct AdaptiveLagging <: AbstractPreconditionerLagging
    max_interval::Int
    gmres_ratio_threshold::Float64
    gmres_abs_threshold::Int
    cfl_ratio_threshold::Float64
end

config_name(::Type{AdaptiveLagging}) = "adaptive"

function from_config(::Type{AdaptiveLagging}, dict::AbstractDict)
    max_interval = optional_int(
        dict, "max_interval", 10, "preconditioner_lagging.max_interval"
    )
    gmres_ratio = optional_float(
        dict, "gmres_ratio_threshold", 1.5, "preconditioner_lagging.gmres_ratio_threshold"
    )
    gmres_abs = optional_int(
        dict, "gmres_abs_threshold", 40, "preconditioner_lagging.gmres_abs_threshold"
    )
    cfl_ratio = optional_float(
        dict, "cfl_ratio_threshold", 2.0, "preconditioner_lagging.cfl_ratio_threshold"
    )
    return AdaptiveLagging(max_interval, gmres_ratio, gmres_abs, cfl_ratio)
end

function validate_component(lag::AdaptiveLagging, ::AbstractString = "")
    lag.max_interval >= 1 ||
        throw(ConfigError("`preconditioner_lagging.max_interval` must be >= 1."))
    lag.gmres_ratio_threshold > 1.0 ||
        throw(ConfigError("`preconditioner_lagging.gmres_ratio_threshold` must be > 1."))
    lag.gmres_abs_threshold >= 1 ||
        throw(ConfigError("`preconditioner_lagging.gmres_abs_threshold` must be >= 1."))
    lag.cfl_ratio_threshold > 1.0 ||
        throw(ConfigError("`preconditioner_lagging.cfl_ratio_threshold` must be > 1."))
    return nothing
end

"""
    LimiterFreezingConfig

Optional steady-state limiter-freezing settings to help eliminate limit cycles across shocks.
"""
struct LimiterFreezingConfig
    enabled::Bool
    residual_threshold::Float64
    min_iterations::Int
end

LimiterFreezingConfig() = LimiterFreezingConfig(false, 1.0e-4, 20)

function LimiterFreezingConfig(dict::AbstractDict)
    enabled = optional_bool(dict, "enabled", false, "limiter_freezing.enabled")
    residual_threshold = optional_float(
        dict, "residual_threshold", 1.0e-4, "limiter_freezing.residual_threshold"
    )
    min_iterations = optional_int(
        dict, "min_iterations", 20, "limiter_freezing.min_iterations"
    )
    return LimiterFreezingConfig(enabled, residual_threshold, min_iterations)
end

function validate_component(lf::LimiterFreezingConfig, ::AbstractString = "")
    lf.residual_threshold > 0.0 ||
        throw(ConfigError("`limiter_freezing.residual_threshold` must be > 0."))
    lf.min_iterations >= 0 ||
        throw(ConfigError("`limiter_freezing.min_iterations` must be >= 0."))
    return nothing
end

"""
    FirstOrderStartupConfig

Optional 1st-order spatial warm-start settings to establish flow and shock topology cleanly
before switching to 2nd-order spatial accuracy.
"""
struct FirstOrderStartupConfig
    enabled::Bool
    max_iterations::Int
    residual_threshold::Float64
    cfl_max::Float64
    cfl_after_switch::Float64
end

FirstOrderStartupConfig() = FirstOrderStartupConfig(false, 50, 1.0e-2, 50.0, 1.0)

function FirstOrderStartupConfig(dict::AbstractDict)
    enabled = optional_bool(dict, "enabled", false, "first_order_startup.enabled")
    max_iterations = optional_int(
        dict, "max_iterations", 50, "first_order_startup.max_iterations"
    )
    residual_threshold = optional_float(
        dict, "residual_threshold", 1.0e-2, "first_order_startup.residual_threshold"
    )
    cfl_max = optional_float(dict, "cfl_max", 50.0, "first_order_startup.cfl_max")
    cfl_after_switch = optional_float(
        dict, "cfl_after_switch", 1.0, "first_order_startup.cfl_after_switch"
    )
    return FirstOrderStartupConfig(
        enabled, max_iterations, residual_threshold, cfl_max, cfl_after_switch
    )
end

function validate_component(fs::FirstOrderStartupConfig, ::AbstractString = "")
    fs.max_iterations >= 0 ||
        throw(ConfigError("`first_order_startup.max_iterations` must be >= 0."))
    fs.residual_threshold > 0.0 ||
        throw(ConfigError("`first_order_startup.residual_threshold` must be > 0."))
    fs.cfl_max > 0.0 ||
        throw(ConfigError("`first_order_startup.cfl_max` must be > 0."))
    fs.cfl_after_switch > 0.0 ||
        throw(ConfigError("`first_order_startup.cfl_after_switch` must be > 0."))
    return nothing
end

"""
    NonlinearSolverConfig

Settings for the outer Newton-PTC nonlinear iteration.
"""
struct NonlinearSolverConfig{
    PTC <: AbstractPTCConfig,
    LS <: AbstractLineSearchConfig,
    LG <: AbstractPreconditionerLagging,
    C <: AbstractConvergenceCriterion
}
    ptc::PTC
    line_search::LS
    preconditioner_lagging::LG
    limiter_freezing::LimiterFreezingConfig
    first_order_startup::FirstOrderStartupConfig
    convergence_criteria::C
    max_iterations::Int
end

function NonlinearSolverConfig(dict::AbstractDict)
    raw_ptc = get(dict, "ptc", nothing)
    ptc = if raw_ptc === nothing
        cfl_init = optional_float(dict, "CFL_init", 0.5, "solver.nonlinear_solver.CFL_init")
        SwitchedEvolutionRelaxationConfig(; cfl_init = cfl_init)
    elseif raw_ptc isa AbstractDict
        pmethod = optional_string(raw_ptc, "method", "switched_evolution_relaxation")
        parse_component(
            AbstractPTCConfig,
            pmethod,
            raw_ptc;
            field = "solver.nonlinear_solver.ptc.method",
            ctx = "solver.nonlinear_solver.ptc"
        )
    else
        throw(ConfigError("`solver.nonlinear_solver.ptc` must be a mapping."))
    end

    raw_ls = get(dict, "line_search", nothing)
    line_search = if raw_ls === nothing
        BacktrackingLineSearchConfig()
    elseif raw_ls isa AbstractString
        parse_component(
            AbstractLineSearchConfig,
            raw_ls,
            nothing;
            field = "solver.nonlinear_solver.line_search"
        )
    elseif raw_ls isa AbstractDict
        ls_type = String(get(raw_ls, "type", get(raw_ls, "method", "backtracking")))
        parse_component(
            AbstractLineSearchConfig,
            ls_type,
            raw_ls;
            field = "solver.nonlinear_solver.line_search"
        )
    else
        throw(ConfigError("`solver.nonlinear_solver.line_search` must be a mapping or string."))
    end

    raw_lag = get(dict, "preconditioner_lagging", nothing)
    lagging = if raw_lag === nothing ||
                 (raw_lag isa AbstractDict && get(raw_lag, "method", nothing) === nothing)
        NoLagging()
    elseif raw_lag isa AbstractDict
        lmethod = String(raw_lag["method"])
        parse_component(
            AbstractPreconditionerLagging,
            lmethod,
            raw_lag;
            field = "solver.nonlinear_solver.preconditioner_lagging.method"
        )
    else
        throw(ConfigError("`solver.nonlinear_solver.preconditioner_lagging` must be a mapping."))
    end

    raw_cc = require_key(dict, "convergence_criteria", "solver.nonlinear_solver")
    cmethod = String(
        require_key(raw_cc, "method", "solver.nonlinear_solver.convergence_criteria")
    )
    cc = parse_component(
        AbstractConvergenceCriterion,
        cmethod,
        raw_cc;
        field = "solver.nonlinear_solver.convergence_criteria.method"
    )

    raw_freeze = get(dict, "limiter_freezing", nothing)
    limiter_freezing = if raw_freeze === nothing
        LimiterFreezingConfig()
    elseif raw_freeze isa AbstractDict
        LimiterFreezingConfig(raw_freeze)
    else
        throw(ConfigError("`solver.nonlinear_solver.limiter_freezing` must be a mapping."))
    end

    raw_startup = get(dict, "first_order_startup", nothing)
    first_order_startup = if raw_startup === nothing
        FirstOrderStartupConfig()
    elseif raw_startup isa AbstractDict
        FirstOrderStartupConfig(raw_startup)
    else
        throw(ConfigError("`solver.nonlinear_solver.first_order_startup` must be a mapping."))
    end

    max_iter = optional_int(
        dict, "max_iterations", 1000, "solver.nonlinear_solver.max_iterations"
    )
    return NonlinearSolverConfig(
        ptc, line_search, lagging, limiter_freezing, first_order_startup, cc, max_iter
    )
end

function validate_component(nl::NonlinearSolverConfig, ::AbstractString = "")
    validate_component(nl.ptc, "solver.nonlinear_solver.ptc")
    validate_component(nl.line_search, "solver.nonlinear_solver.line_search")
    validate_component(
        nl.preconditioner_lagging, "solver.nonlinear_solver.preconditioner_lagging"
    )
    validate_component(nl.limiter_freezing, "solver.nonlinear_solver.limiter_freezing")
    validate_component(nl.first_order_startup, "solver.nonlinear_solver.first_order_startup")
    validate_component(
        nl.convergence_criteria, "solver.nonlinear_solver.convergence_criteria"
    )
    nl.max_iterations >= 1 ||
        throw(ConfigError("Nonlinear solver max_iterations must be >= 1."))
    return nothing
end

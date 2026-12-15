"""
    SwitchedEvolutionRelaxationConfig <: AbstractPTCConfig

Switched Evolution Relaxation (SER) / Constrained-PTC pseudo-time-step CFL evolution
parameters. Setting `min_growth_factor == 1.0` (default) recovers pure Kelley-Keyes SER;
setting `min_growth_factor > 1.0` (e.g., `1.4`) enables Constrained-PTC / ADflow ANK
multiplicative CFL progression on accepted full steps (`α == α_init`).
"""
struct SwitchedEvolutionRelaxationConfig <: AbstractPTCConfig
    cfl_init::Float64
    cfl_min::Float64
    cfl_max::Float64
    β::Float64
    shrink_on_failure::Float64
    max_growth_factor::Float64
    min_growth_factor::Float64
end

function SwitchedEvolutionRelaxationConfig(
        cfl_init::Float64,
        cfl_min::Float64,
        cfl_max::Float64,
        β::Float64,
        shrink_on_failure::Float64,
        max_growth_factor::Float64
)
    return SwitchedEvolutionRelaxationConfig(
        cfl_init,
        cfl_min,
        cfl_max,
        β,
        shrink_on_failure,
        max_growth_factor,
        1.0
    )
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
    min_growth_factor = parse_float(
        get(dict, "min_growth_factor", 1.0),
        "solver.nonlinear_solver.ptc.min_growth_factor"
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

"""
    BacktrackingLineSearchConfig <: AbstractLineSearchConfig

Monotone Armijo backtracking line search on the PTC nonlinear residual with analytical
positivity/relative-change step limiting and optional 2-point quadratic / 3-point cubic
polynomial step prediction.
"""
struct BacktrackingLineSearchConfig <: AbstractLineSearchConfig
    α_init::Float64
    α_min::Float64
    shrink::Float64
    max_steps::Int
    c1::Float64
    max_rel_change::Float64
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
        0.5,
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
    max_rel_change = parse_float(get(dict, "max_rel_change", 0.5), "line_search.max_rel_change")
    use_quadratic_model = parse_bool(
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
        max_rel_change,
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
    max_interval = parse_int(get(dict, "max_interval", 10), "preconditioner_lagging.max_interval")
    gmres_ratio = parse_float(
        get(dict, "gmres_ratio_threshold", 1.5),
        "preconditioner_lagging.gmres_ratio_threshold"
    )
    gmres_abs = parse_int(
        get(dict, "gmres_abs_threshold", 40),
        "preconditioner_lagging.gmres_abs_threshold"
    )
    cfl_ratio = parse_float(
        get(dict, "cfl_ratio_threshold", 2.0),
        "preconditioner_lagging.cfl_ratio_threshold"
    )
    return AdaptiveLagging(max_interval, gmres_ratio, gmres_abs, cfl_ratio)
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
    enabled = parse_bool(get(dict, "enabled", false), "limiter_freezing.enabled")
    residual_threshold = parse_float(
        get(dict, "residual_threshold", 1.0e-4), "limiter_freezing.residual_threshold"
    )
    min_iterations = parse_int(
        get(dict, "min_iterations", 20), "limiter_freezing.min_iterations"
    )
    return LimiterFreezingConfig(enabled, residual_threshold, min_iterations)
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
    enabled = parse_bool(get(dict, "enabled", false), "first_order_startup.enabled")
    max_iterations = parse_int(
        get(dict, "max_iterations", 50), "first_order_startup.max_iterations"
    )
    residual_threshold = parse_float(
        get(dict, "residual_threshold", 1.0e-2), "first_order_startup.residual_threshold"
    )
    cfl_max = parse_float(get(dict, "cfl_max", 50.0), "first_order_startup.cfl_max")
    cfl_after_switch = parse_float(
        get(dict, "cfl_after_switch", 1.0), "first_order_startup.cfl_after_switch"
    )
    return FirstOrderStartupConfig(
        enabled, max_iterations, residual_threshold, cfl_max, cfl_after_switch
    )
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

function NonlinearSolverConfig(
        ptc::PTC,
        line_search::LS,
        lagging::LG,
        cc::C,
        max_iter::Int
) where {
        PTC <: AbstractPTCConfig,
        LS <: AbstractLineSearchConfig,
        LG <: AbstractPreconditionerLagging,
        C <: AbstractConvergenceCriterion
}
    return NonlinearSolverConfig(
        ptc,
        line_search,
        lagging,
        LimiterFreezingConfig(),
        FirstOrderStartupConfig(),
        cc,
        max_iter
    )
end

function NonlinearSolverConfig(
        ptc::PTC,
        line_search::LS,
        lagging::LG,
        limiter_freezing::LimiterFreezingConfig,
        cc::C,
        max_iter::Int
) where {
        PTC <: AbstractPTCConfig,
        LS <: AbstractLineSearchConfig,
        LG <: AbstractPreconditionerLagging,
        C <: AbstractConvergenceCriterion
}
    return NonlinearSolverConfig(
        ptc,
        line_search,
        lagging,
        limiter_freezing,
        FirstOrderStartupConfig(),
        cc,
        max_iter
    )
end

function NonlinearSolverConfig(dict::AbstractDict)
    raw_ptc = get(dict, "ptc", nothing)
    ptc = if raw_ptc === nothing
        cfl_init = parse_float(get(dict, "CFL_init", 0.5), "solver.nonlinear_solver.CFL_init")
        SwitchedEvolutionRelaxationConfig(
            cfl_init, min(0.1, cfl_init), 1.0e6, 1.0, 0.5, 10.0
        )
    elseif raw_ptc isa AbstractDict
        pmethod = String(get(raw_ptc, "method", "switched_evolution_relaxation"))
        parse_component(
            AbstractPTCConfig,
            pmethod,
            raw_ptc;
            field = "solver.nonlinear_solver.ptc.method"
        )
    else
        throw(ConfigError("`solver.nonlinear_solver.ptc` must be a mapping."))
    end

    raw_ls = get(dict, "line_search", nothing)
    line_search = if raw_ls === nothing
        BacktrackingLineSearchConfig(1.0, 1.0e-4, 0.5, 10)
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

    max_iter = parse_int(
        get(dict, "max_iterations", 1000),
        "solver.nonlinear_solver.max_iterations"
    )
    return NonlinearSolverConfig(
        ptc, line_search, lagging, limiter_freezing, first_order_startup, cc, max_iter
    )
end

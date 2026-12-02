"""
    ParallelConfig

MPI process count configuration.
"""
struct ParallelConfig
    processes::Int
end

function ParallelConfig(dict::AbstractDict)
    ParallelConfig(parse_int(get(dict, "processes", 1), "solver.parallel.processes"))
end

"""
    JuliaNativeBackend <: AbstractLinearSolverBackend

Pure-Julia Krylov + `MPIVector` linear solver backend.
"""
struct JuliaNativeBackend <: AbstractLinearSolverBackend end

config_name(::Type{JuliaNativeBackend}) = "Julia_native"
from_config(::Type{JuliaNativeBackend}, ::AbstractDict) = JuliaNativeBackend()

"""
    ILUPreconditionerConfig <: AbstractPreconditionerConfig

Restricted Additive Schwarz (RAS) + point-block ILU(k) preconditioner settings.
"""
struct ILUPreconditionerConfig <: AbstractPreconditionerConfig
    fillin_level::Int
    ras_overlap::Int
end

config_name(::Type{ILUPreconditionerConfig}) = "ILU"

function from_config(::Type{ILUPreconditionerConfig}, dict::AbstractDict)
    fillin = parse_int(get(dict, "fillin_level", 0), "preconditioner.fillin_level")
    overlap = parse_int(get(dict, "RAS_overlap", 0), "preconditioner.RAS_overlap")
    return ILUPreconditionerConfig(fillin, overlap)
end

"""
    ConstRelativeResidualDrop <: AbstractConvergenceCriterion

Stop when relative residual norm drops below `value`.
"""
struct ConstRelativeResidualDrop <: AbstractConvergenceCriterion
    value::Float64
end

config_name(::Type{ConstRelativeResidualDrop}) = "const_relative_residual_drop"

function from_config(::Type{ConstRelativeResidualDrop}, dict::AbstractDict)
    val = parse_float(
        require_key(dict, "value", "convergence_criteria"),
        "convergence_criteria.value"
    )
    return ConstRelativeResidualDrop(val)
end

"""
    EisenstatWalkerCriterion <: AbstractConvergenceCriterion

Dynamic forcing-term convergence criterion for inexact Newton-Krylov methods.
"""
struct EisenstatWalkerCriterion <: AbstractConvergenceCriterion
    η_init::Float64
    η_max::Float64
    γ_ew::Float64
    α_ew::Float64
end

config_name(::Type{EisenstatWalkerCriterion}) = "eisenstat_walker"

function from_config(::Type{EisenstatWalkerCriterion}, dict::AbstractDict)
    η_init = parse_float(get(dict, "eta_init", 0.5), "eisenstat_walker.eta_init")
    η_max = parse_float(get(dict, "eta_max", 0.9), "eisenstat_walker.eta_max")
    γ_ew = parse_float(get(dict, "gamma", 0.9), "eisenstat_walker.gamma")
    α_ew = parse_float(get(dict, "alpha", 2.0), "eisenstat_walker.alpha")
    return EisenstatWalkerCriterion(η_init, η_max, γ_ew, α_ew)
end

"""
    BacktrackingLineSearchConfig <: AbstractLineSearchConfig

Positivity-preserving backtracking line search configuration.
"""
struct BacktrackingLineSearchConfig <: AbstractLineSearchConfig
    α_init::Float64
    α_min::Float64
    shrink::Float64
    max_steps::Int
end

config_name(::Type{BacktrackingLineSearchConfig}) = "backtracking"

function from_config(::Type{BacktrackingLineSearchConfig}, dict::AbstractDict)
    α_init = parse_float(get(dict, "alpha_init", 1.0), "line_search.alpha_init")
    α_min = parse_float(get(dict, "alpha_min", 1.0e-4), "line_search.alpha_min")
    shrink = parse_float(get(dict, "shrink", 0.5), "line_search.shrink")
    max_steps = parse_int(get(dict, "max_steps", 10), "line_search.max_steps")
    return BacktrackingLineSearchConfig(α_init, α_min, shrink, max_steps)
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
    LinearSolverConfig

Settings for the inner Krylov linear solver, preconditioner, and stopping criterion.
"""
struct LinearSolverConfig{
    B <: AbstractLinearSolverBackend,
    P <: AbstractPreconditionerConfig,
    C <: AbstractConvergenceCriterion
}
    backend::B
    solver::String
    restart::Int
    preconditioner::P
    convergence_criteria::C
    max_iterations::Int
end

function LinearSolverConfig(dict::AbstractDict)
    bname = String(get(dict, "backend", "Julia_native"))
    backend = parse_component(
        AbstractLinearSolverBackend,
        bname,
        nothing;
        field = "solver.linear_solver.backend"
    )
    solver = String(get(dict, "solver", "GMRES"))
    restart = parse_int(get(dict, "restart", 30), "solver.linear_solver.restart")

    raw_prec = require_key(dict, "preconditioner", "solver.linear_solver")
    ptype = String(require_key(raw_prec, "type", "solver.linear_solver.preconditioner"))
    preconditioner = parse_component(
        AbstractPreconditionerConfig,
        ptype,
        raw_prec;
        field = "solver.linear_solver.preconditioner.type"
    )

    raw_cc = require_key(dict, "convergence_criteria", "solver.linear_solver")
    cmethod = String(require_key(raw_cc, "method", "solver.linear_solver.convergence_criteria"))
    cc = parse_component(
        AbstractConvergenceCriterion,
        cmethod,
        raw_cc;
        field = "solver.linear_solver.convergence_criteria.method"
    )

    max_iter = parse_int(get(dict, "max_iterations", 1000), "solver.linear_solver.max_iterations")
    return LinearSolverConfig(backend, solver, restart, preconditioner, cc, max_iter)
end

"""
    NonlinearSolverConfig

Settings for the outer Newton-PTC nonlinear iteration.
"""
struct NonlinearSolverConfig{
    LS <: AbstractLineSearchConfig,
    LG <: AbstractPreconditionerLagging,
    C <: AbstractConvergenceCriterion
}
    cfl_init::Float64
    line_search::LS
    preconditioner_lagging::LG
    convergence_criteria::C
    max_iterations::Int
end

function NonlinearSolverConfig(dict::AbstractDict)
    cfl_init = parse_float(get(dict, "CFL_init", 0.5), "solver.nonlinear_solver.CFL_init")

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
        require_key(raw_cc, "method", "solver.nonlinear_solver.convergence_criteria"),
    )
    cc = parse_component(
        AbstractConvergenceCriterion,
        cmethod,
        raw_cc;
        field = "solver.nonlinear_solver.convergence_criteria.method"
    )

    max_iter = parse_int(
        get(dict, "max_iterations", 1000),
        "solver.nonlinear_solver.max_iterations"
    )
    return NonlinearSolverConfig(cfl_init, line_search, lagging, cc, max_iter)
end

"""
    SolverConfig

Parallel, linear solver, and nonlinear solver settings.
"""
struct SolverConfig
    parallel::ParallelConfig
    linear_solver::LinearSolverConfig
    nonlinear_solver::NonlinearSolverConfig
end

function SolverConfig(dict::AbstractDict)
    par = ParallelConfig(get(dict, "parallel", Dict{String, Any}()))
    lin = LinearSolverConfig(require_key(dict, "linear_solver", "solver"))
    nonlin = NonlinearSolverConfig(require_key(dict, "nonlinear_solver", "solver"))
    return SolverConfig(par, lin, nonlin)
end

"""
    SimulationConfig

Root immutable configuration object parsed from a YAML simulation file.
"""
struct SimulationConfig
    metadata::MetadataConfig
    mesh::MeshConfig
    physics::PhysicsConfig
    solver::SolverConfig
end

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
    fillin = optional_int(dict, "fillin_level", 0, "preconditioner.fillin_level")
    overlap = optional_int(dict, "RAS_overlap", 0, "preconditioner.RAS_overlap")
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

Dynamic forcing-term convergence criterion (Eisenstat & Walker 1996, Choice 2; Kelley 2003)
for inexact Newton-Krylov methods.
"""
struct EisenstatWalkerCriterion <: AbstractConvergenceCriterion
    η_init::Float64
    η_max::Float64
    γ_ew::Float64
    α_ew::Float64
    η_min::Float64
end

function EisenstatWalkerCriterion(
        η_init::Float64, η_max::Float64, γ_ew::Float64, α_ew::Float64
)
    return EisenstatWalkerCriterion(η_init, η_max, γ_ew, α_ew, 1.0e-12)
end

config_name(::Type{EisenstatWalkerCriterion}) = "eisenstat_walker"

function from_config(::Type{EisenstatWalkerCriterion}, dict::AbstractDict)
    η_init = optional_float(dict, "eta_init", 0.1, "eisenstat_walker.eta_init")
    η_max = optional_float(dict, "eta_max", 0.5, "eisenstat_walker.eta_max")
    γ_ew = optional_float(dict, "gamma", 0.9, "eisenstat_walker.gamma")
    α_ew = optional_float(dict, "alpha", 2.0, "eisenstat_walker.alpha")
    η_min = optional_float(dict, "eta_min", 1.0e-12, "eisenstat_walker.eta_min")
    return EisenstatWalkerCriterion(η_init, η_max, γ_ew, α_ew, η_min)
end

function validate_component(cc::EisenstatWalkerCriterion, ::AbstractString = "")
    0.0 < cc.η_min <= cc.η_init <= cc.η_max <= 1.0 ||
        throw(ConfigError("`eisenstat_walker` must satisfy 0 < eta_min <= eta_init <= eta_max <= 1."))
    return nothing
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
    cmethod = String(
        require_key(raw_cc, "method", "solver.linear_solver.convergence_criteria")
    )
    cc = parse_component(
        AbstractConvergenceCriterion,
        cmethod,
        raw_cc;
        field = "solver.linear_solver.convergence_criteria.method"
    )

    max_iter = optional_int(
        dict, "max_iterations", 1000, "solver.linear_solver.max_iterations"
    )
    return LinearSolverConfig(backend, solver, restart, preconditioner, cc, max_iter)
end

function validate_component(lin::LinearSolverConfig, ::AbstractString = "")
    lin.max_iterations >= 1 ||
        throw(ConfigError("Linear solver max_iterations must be >= 1."))
    validate_component(lin.preconditioner, "solver.linear_solver.preconditioner")
    validate_component(
        lin.convergence_criteria, "solver.linear_solver.convergence_criteria"
    )
    return nothing
end

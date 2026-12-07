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
    η_min::Float64
end

function EisenstatWalkerCriterion(
        η_init::Float64, η_max::Float64, γ_ew::Float64, α_ew::Float64
)
    return EisenstatWalkerCriterion(η_init, η_max, γ_ew, α_ew, 1.0e-6)
end

config_name(::Type{EisenstatWalkerCriterion}) = "eisenstat_walker"

function from_config(::Type{EisenstatWalkerCriterion}, dict::AbstractDict)
    η_init = parse_float(get(dict, "eta_init", 0.1), "eisenstat_walker.eta_init")
    η_max = parse_float(get(dict, "eta_max", 0.1), "eisenstat_walker.eta_max")
    γ_ew = parse_float(get(dict, "gamma", 0.9), "eisenstat_walker.gamma")
    α_ew = parse_float(get(dict, "alpha", 2.0), "eisenstat_walker.alpha")
    η_min = parse_float(get(dict, "eta_min", 1.0e-6), "eisenstat_walker.eta_min")
    return EisenstatWalkerCriterion(η_init, η_max, γ_ew, α_ew, η_min)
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
        require_key(raw_cc, "method", "solver.nonlinear_solver.convergence_criteria"),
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

"""
    AdjointSolverConfig

Linear solver and output settings for discrete adjoint solves (triggered automatically
whenever one or more configured monitors specify `adjoint: true`).
"""
struct AdjointSolverConfig
    restart::Int
    max_iterations::Int
    tolerance::Float64
    export_vtk::Bool
    vtk_prefix::String
    sensitivity_file::String
    ptc_cfl::Float64
end

function AdjointSolverConfig()
    return AdjointSolverConfig(100, 500, 1.0e-10, true, "", "adjoint_sensitivities", Inf)
end

function AdjointSolverConfig(dict::AbstractDict)
    restart = parse_int(get(dict, "restart", 100), "solver.adjoint.restart")
    max_iter = parse_int(get(dict, "max_iterations", 500), "solver.adjoint.max_iterations")
    tol = parse_float(get(dict, "tolerance", 1.0e-10), "solver.adjoint.tolerance")
    export_vtk = parse_bool(get(dict, "export_vtk", true), "solver.adjoint.export_vtk")
    vtk_prefix = String(strip(String(get(dict, "vtk_prefix", ""))))
    sens_file = String(strip(String(get(dict, "sensitivity_file", "adjoint_sensitivities"))))
    raw_cfl = get(dict, "ptc_cfl", Inf)
    ptc_cfl = raw_cfl === nothing ? Inf : parse_float(raw_cfl, "solver.adjoint.ptc_cfl")
    return AdjointSolverConfig(
        restart, max_iter, tol, export_vtk, vtk_prefix, sens_file, ptc_cfl)
end

"""
    SolverConfig

Parallel, linear solver, nonlinear solver, and discrete adjoint settings.
"""
struct SolverConfig
    parallel::ParallelConfig
    linear_solver::LinearSolverConfig
    nonlinear_solver::NonlinearSolverConfig
    adjoint::AdjointSolverConfig
end

function SolverConfig(
        parallel::ParallelConfig,
        linear_solver::LinearSolverConfig,
        nonlinear_solver::NonlinearSolverConfig
)
    return SolverConfig(parallel, linear_solver, nonlinear_solver, AdjointSolverConfig())
end

function SolverConfig(dict::AbstractDict)
    par = ParallelConfig(get(dict, "parallel", Dict{String, Any}()))
    lin = LinearSolverConfig(require_key(dict, "linear_solver", "solver"))
    nonlin = NonlinearSolverConfig(require_key(dict, "nonlinear_solver", "solver"))
    raw_adj = get(dict, "adjoint", nothing)
    adj = if raw_adj === nothing
        AdjointSolverConfig()
    elseif raw_adj isa AbstractDict
        AdjointSolverConfig(raw_adj)
    else
        throw(ConfigError("`solver.adjoint` must be a mapping."))
    end
    return SolverConfig(par, lin, nonlin, adj)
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
    output::OutputConfig
    monitors::Vector{AbstractMonitorConfig}
end

function SimulationConfig(
        metadata::MetadataConfig,
        mesh::MeshConfig,
        physics::PhysicsConfig,
        solver::SolverConfig
)
    return SimulationConfig(
        metadata, mesh, physics, solver, OutputConfig(), AbstractMonitorConfig[]
    )
end

function SimulationConfig(
        metadata::MetadataConfig,
        mesh::MeshConfig,
        physics::PhysicsConfig,
        solver::SolverConfig,
        output::OutputConfig
)
    return SimulationConfig(
        metadata, mesh, physics, solver, output, AbstractMonitorConfig[])
end

"""
    has_adjoint_monitors(cfg::SimulationConfig) -> Bool

Return `true` if at least one monitor in `cfg.monitors` enables `adjoint: true`.
"""
@inline has_adjoint_monitors(cfg::SimulationConfig)::Bool = any(m -> m.adjoint, cfg.monitors)

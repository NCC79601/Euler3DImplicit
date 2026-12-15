"""
    ParallelConfig

MPI process count configuration.
"""
struct ParallelConfig
    processes::Int
end

function ParallelConfig(dict::AbstractDict)
    ParallelConfig(optional_int(dict, "processes", 1, "solver.parallel.processes"))
end

function validate_component(par::ParallelConfig, ::AbstractString = "")
    par.processes >= 1 ||
        throw(ConfigError("`solver.parallel.processes` must be >= 1."))
    return nothing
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

function validate_component(sol::SolverConfig, ::AbstractString = "")
    validate_component(sol.parallel, "solver.parallel")
    validate_component(sol.linear_solver, "solver.linear_solver")
    validate_component(sol.nonlinear_solver, "solver.nonlinear_solver")
    validate_component(sol.adjoint, "solver.adjoint")
    return nothing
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
        solver::SolverConfig,
        output::OutputConfig = OutputConfig()
)
    return SimulationConfig(
        metadata, mesh, physics, solver, output, AbstractMonitorConfig[]
    )
end

function Base.show(io::IO, cfg::SimulationConfig)
    phys = cfg.physics
    print(
        io,
        "SimulationConfig(\"",
        cfg.metadata.name,
        "\", order=",
        phys.accuracy_order,
        ", flux=",
        config_name(typeof(phys.flux)),
        ", limiter=",
        config_name(typeof(phys.limiter)),
        ", bcs=",
        length(phys.boundary_conditions),
        ", monitors=",
        length(cfg.monitors),
        ", ranks=",
        cfg.solver.parallel.processes,
        ")"
    )
end

"""
    has_adjoint_monitors(cfg::SimulationConfig) -> Bool

Return `true` if at least one monitor in `cfg.monitors` enables `adjoint: true`.
"""
@inline has_adjoint_monitors(cfg::SimulationConfig)::Bool = any(m -> m.adjoint, cfg.monitors)

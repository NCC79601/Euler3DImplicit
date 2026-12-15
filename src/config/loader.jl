"""
    load_config(path::AbstractString) -> SimulationConfig

Load, parse, and validate a YAML simulation configuration file from `path`.
Relative `mesh_file` paths are resolved relative to the directory containing `path`.
"""
function load_config(path::AbstractString)::SimulationConfig
    abs_path = abspath(path)
    isfile(abs_path) || throw(ConfigError("Configuration file not found: $abs_path"))
    raw = YAML.load_file(abs_path)
    if !(raw isa AbstractDict)
        throw(ConfigError("Top-level YAML document must be a mapping: $abs_path"))
    end

    base_dir = dirname(abs_path)
    metadata = MetadataConfig(get(raw, "metadata", Dict{String, Any}()))
    mesh = MeshConfig(require_key(raw, "mesh", "root"); base_dir = base_dir)
    physics = PhysicsConfig(require_key(raw, "physics", "root"))
    solver = SolverConfig(require_key(raw, "solver", "root"))
    output = OutputConfig(
        get(raw, "output", Dict{String, Any}());
        base_dir = base_dir,
        case_name = metadata.name
    )
    monitors = parse_monitors(get(raw, "monitors", nothing))

    cfg = SimulationConfig(metadata, mesh, physics, solver, output, monitors)
    validate_config(cfg)
    return cfg
end

"""
    validate_config(cfg::SimulationConfig)

Verify physical positivity, solver settings, monitor DAG consistency, and zone/interface
references by dispatching `validate_component` across all subsystems. Throws `ConfigError`
on invalid configuration values.
"""
function validate_config(cfg::SimulationConfig)
    validate_component(cfg.mesh, "mesh")
    validate_component(cfg.physics, "physics")
    validate_component(cfg.solver, "solver")
    validate_component(cfg.output, "output")
    _validate_monitors(cfg.monitors)

    if has_adjoint_monitors(cfg)
        for bc in cfg.physics.boundary_conditions
            if bc isa OutletBC && bc.pressure_mode == "average"
                @warn (
                    "Outlet `$(bc.name)` uses `pressure_mode: average` with discrete adjoint " *
                    "monitors enabled; pure average static-pressure outlets are weakly " *
                    "ill-posed for transverse modes and may degrade adjoint linear solver " *
                    "conditioning (consider `pressure_mode: uniform` for steady adjoints)."
                )
            end
        end
    end

    return nothing
end

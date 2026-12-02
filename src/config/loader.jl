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

    cfg = SimulationConfig(metadata, mesh, physics, solver)
    validate_config(cfg)
    return cfg
end

"""
    validate_config(cfg::SimulationConfig)

Verify physical positivity, solver settings, and zone/interface consistency.
Throws `ConfigError` on invalid configuration values.
"""
function validate_config(cfg::SimulationConfig)
    zone_names = Set{String}()
    for z in cfg.mesh.zones
        if z.name in zone_names
            throw(ConfigError("Duplicate mesh zone name \"$(z.name)\"."))
        end
        push!(zone_names, z.name)
    end

    for iface in cfg.mesh.interfaces
        if iface isa TranslationalPeriodicConfig
            if !(iface.side_a.zone in zone_names)
                throw(
                    ConfigError(
                    "Periodic interface \"$(iface.name)\" references unknown zone \"$(iface.side_a.zone)\".",
                ),
                )
            end
            if !(iface.side_b.zone in zone_names)
                throw(
                    ConfigError(
                    "Periodic interface \"$(iface.name)\" references unknown zone \"$(iface.side_b.zone)\".",
                ),
                )
            end
            if isempty(iface.side_a.patch_names) || isempty(iface.side_b.patch_names)
                throw(
                    ConfigError(
                    "Periodic interface \"$(iface.name)\" must specify non-empty patch lists on both sides.",
                ),
                )
            end
        end
    end

    phys = cfg.physics
    if !(phys.accuracy_order in (1, 2))
        throw(
            ConfigError(
            "`physics.accuracy_order` must be 1 or 2, got $(phys.accuracy_order).",
        ),
        )
    end
    if phys.fluid isa IdealAir
        phys.fluid.γ > 1.0 || throw(ConfigError("Ideal gas γ must be > 1."))
        phys.fluid.R > 0.0 || throw(ConfigError("Gas constant R must be > 0."))
    end

    for bc in phys.boundary_conditions
        if bc isa InletBC
            bc.total_pressure > 0.0 ||
                throw(ConfigError("Inlet `$(bc.name)` total_pressure must be > 0."))
            bc.total_temperature > 0.0 ||
                throw(ConfigError("Inlet `$(bc.name)` total_temperature must be > 0."))
        elseif bc isa OutletBC
            bc.static_pressure > 0.0 ||
                throw(ConfigError("Outlet `$(bc.name)` static_pressure must be > 0."))
            bc.backflow_temperature > 0.0 ||
                throw(ConfigError("Outlet `$(bc.name)` backflow_temperature must be > 0."))
        elseif bc isa FarfieldBC
            bc.pressure > 0.0 ||
                throw(ConfigError("Farfield `$(bc.name)` pressure must be > 0."))
            bc.temperature > 0.0 ||
                throw(ConfigError("Farfield `$(bc.name)` temperature must be > 0."))
        end
    end

    ic = phys.initial_conditions
    if ic isa UniformIC
        ic.pressure > 0.0 || throw(ConfigError("Initial condition pressure must be > 0."))
        ic.temperature > 0.0 ||
            throw(ConfigError("Initial condition temperature must be > 0."))
    end

    sol = cfg.solver
    sol.parallel.processes >= 1 ||
        throw(ConfigError("`solver.parallel.processes` must be >= 1."))
    sol.linear_solver.max_iterations >= 1 ||
        throw(ConfigError("Linear solver max_iterations must be >= 1."))
    sol.nonlinear_solver.cfl_init > 0.0 ||
        throw(ConfigError("`CFL_init` must be > 0."))
    sol.nonlinear_solver.max_iterations >= 1 ||
        throw(ConfigError("Nonlinear solver max_iterations must be >= 1."))

    return nothing
end

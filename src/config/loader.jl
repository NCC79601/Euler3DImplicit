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

    cfg = SimulationConfig(metadata, mesh, physics, solver, output)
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

    ref = phys.reference_state
    if !(ref.method in ("auto", "manual"))
        throw(
            ConfigError(
            "`physics.reference_state.method` must be \"auto\" or \"manual\", got \"$(ref.method)\".",
        ),
        )
    end
    if ref.method == "manual"
        (ref.pressure !== nothing && ref.pressure > 0.0) ||
            throw(ConfigError("Manual reference_state requires positive `pressure`."))
        (ref.temperature !== nothing && ref.temperature > 0.0) ||
            throw(ConfigError("Manual reference_state requires positive `temperature`."))
    end
    if ref.length !== nothing && ref.length <= 0.0
        throw(ConfigError("`physics.reference_state.length` must be > 0."))
    end

    if phys.gradient isa WLSQGradientConfig
        phys.gradient.weight_power >= 0.0 ||
            throw(ConfigError("`physics.gradient.weight_power` must be >= 0."))
    end

    for bc in phys.boundary_conditions
        if bc isa InletBC
            bc.total_pressure > 0.0 ||
                throw(ConfigError("Inlet `$(bc.name)` total_pressure must be > 0."))
            bc.total_temperature > 0.0 ||
                throw(ConfigError("Inlet `$(bc.name)` total_temperature must be > 0."))
            if !(bc.direction_method in ("normal_to_patch", "vector"))
                throw(
                    ConfigError(
                    "Inlet `$(bc.name)` direction method \"$(bc.direction_method)\" is unsupported (use \"normal_to_patch\" or \"vector\").",
                ),
                )
            end
            if bc.direction_method == "vector" && norm(bc.direction_vector) == 0.0
                throw(
                    ConfigError(
                    "Inlet `$(bc.name)` with `method: vector` requires a non-zero `vector`.",
                ),
                )
            end
        elseif bc isa SupersonicInletBC
            bc.mach > 0.0 ||
                throw(ConfigError("SupersonicInlet `$(bc.name)` mach must be > 0."))
            bc.pressure > 0.0 ||
                throw(ConfigError("SupersonicInlet `$(bc.name)` pressure must be > 0."))
            bc.temperature > 0.0 ||
                throw(ConfigError("SupersonicInlet `$(bc.name)` temperature must be > 0."))
            norm(bc.direction) > 0.0 ||
                throw(ConfigError("SupersonicInlet `$(bc.name)` direction must be non-zero."))
        elseif bc isa OutletBC
            bc.static_pressure > 0.0 ||
                throw(ConfigError("Outlet `$(bc.name)` static_pressure must be > 0."))
            bc.backflow_temperature > 0.0 ||
                throw(ConfigError("Outlet `$(bc.name)` backflow_temperature must be > 0."))
            if !(bc.pressure_mode in ("uniform", "average"))
                throw(
                    ConfigError(
                    "Outlet `$(bc.name)` pressure_mode must be \"uniform\" or \"average\", got \"$(bc.pressure_mode)\".",
                ),
                )
            end
            0.0 <= bc.profile_blend <= 1.0 ||
                throw(ConfigError("Outlet `$(bc.name)` profile_blend must be in [0, 1]."))
        elseif bc isa FarfieldBC
            bc.pressure > 0.0 ||
                throw(ConfigError("Farfield `$(bc.name)` pressure must be > 0."))
            bc.temperature > 0.0 ||
                throw(ConfigError("Farfield `$(bc.name)` temperature must be > 0."))
            norm(bc.direction) > 0.0 ||
                throw(ConfigError("Farfield `$(bc.name)` direction must be non-zero."))
            if !(bc.method in ("riemann", "nrbc_1d"))
                throw(
                    ConfigError(
                    "Farfield `$(bc.name)` method must be \"riemann\" or \"nrbc_1d\", got \"$(bc.method)\".",
                ),
                )
            end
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
    lin_cc = sol.linear_solver.convergence_criteria
    if lin_cc isa EisenstatWalkerCriterion
        0.0 < lin_cc.η_min <= lin_cc.η_init <= lin_cc.η_max <= 1.0 ||
            throw(ConfigError("`eisenstat_walker` must satisfy 0 < eta_min <= eta_init <= eta_max <= 1."))
    end

    ptc = sol.nonlinear_solver.ptc
    if ptc isa SwitchedEvolutionRelaxationConfig
        ptc.cfl_init > 0.0 || throw(ConfigError("`ptc.CFL_init` must be > 0."))
        ptc.cfl_min > 0.0 || throw(ConfigError("`ptc.CFL_min` must be > 0."))
        ptc.cfl_max >= ptc.cfl_min ||
            throw(ConfigError("`ptc.CFL_max` must be >= `ptc.CFL_min`."))
        ptc.β > 0.0 || throw(ConfigError("`ptc.beta` must be > 0."))
        0.0 < ptc.shrink_on_failure < 1.0 ||
            throw(ConfigError("`ptc.shrink_on_failure` must be in (0, 1)."))
        ptc.max_growth_factor >= 1.0 ||
            throw(ConfigError("`ptc.max_growth_factor` must be >= 1."))
    end

    ls = sol.nonlinear_solver.line_search
    if ls isa BacktrackingLineSearchConfig
        0.0 < ls.α_min <= ls.α_init <= 1.0 ||
            throw(ConfigError("`line_search` must satisfy 0 < alpha_min <= alpha_init <= 1."))
        0.0 < ls.shrink < 1.0 ||
            throw(ConfigError("`line_search.shrink` must be in (0, 1)."))
        ls.max_steps >= 1 || throw(ConfigError("`line_search.max_steps` must be >= 1."))
        0.0 <= ls.c1 < 1.0 || throw(ConfigError("`line_search.c1` must be in [0, 1)."))
        ls.μ_rise >= 1.0 || throw(ConfigError("`line_search.mu_rise` must be >= 1."))
        ls.cfl_ref >= 0.0 || throw(ConfigError("`line_search.cfl_ref` must be >= 0."))
        ls.nonmonotone_window >= 1 ||
            throw(ConfigError("`line_search.nonmonotone_window` must be >= 1."))
        0.0 < ls.max_rel_change <= 1.0 ||
            throw(ConfigError("`line_search.max_rel_change` must be in (0, 1]."))
        0.0 < ls.σ_min <= ls.σ_max < 1.0 ||
            throw(ConfigError("`line_search.quadratic_safeguard` must satisfy 0 < sigma_min <= sigma_max < 1."))
    end

    lag = sol.nonlinear_solver.preconditioner_lagging
    if lag isa FixedIntervalLagging
        lag.interval >= 1 ||
            throw(ConfigError("`preconditioner_lagging.interval` must be >= 1."))
    elseif lag isa AdaptiveLagging
        lag.max_interval >= 1 ||
            throw(ConfigError("`preconditioner_lagging.max_interval` must be >= 1."))
        lag.gmres_ratio_threshold > 1.0 ||
            throw(ConfigError("`preconditioner_lagging.gmres_ratio_threshold` must be > 1."))
        lag.gmres_abs_threshold >= 1 ||
            throw(ConfigError("`preconditioner_lagging.gmres_abs_threshold` must be >= 1."))
        lag.cfl_ratio_threshold > 1.0 ||
            throw(ConfigError("`preconditioner_lagging.cfl_ratio_threshold` must be > 1."))
    end

    lf = sol.nonlinear_solver.limiter_freezing
    lf.residual_threshold > 0.0 ||
        throw(ConfigError("`limiter_freezing.residual_threshold` must be > 0."))
    lf.min_iterations >= 0 ||
        throw(ConfigError("`limiter_freezing.min_iterations` must be >= 0."))

    fs = sol.nonlinear_solver.first_order_startup
    fs.max_iterations >= 0 ||
        throw(ConfigError("`first_order_startup.max_iterations` must be >= 0."))
    fs.residual_threshold > 0.0 ||
        throw(ConfigError("`first_order_startup.residual_threshold` must be > 0."))
    fs.cfl_max > 0.0 ||
        throw(ConfigError("`first_order_startup.cfl_max` must be > 0."))
    fs.cfl_after_switch > 0.0 ||
        throw(ConfigError("`first_order_startup.cfl_after_switch` must be > 0."))

    sol.nonlinear_solver.max_iterations >= 1 ||
        throw(ConfigError("Nonlinear solver max_iterations must be >= 1."))
    cfg.output.print_interval >= 1 ||
        throw(ConfigError("`output.print_interval` must be >= 1."))
    cfg.output.header_interval >= 0 ||
        throw(ConfigError("`output.header_interval` must be >= 0."))

    return nothing
end

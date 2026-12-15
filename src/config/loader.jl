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

function _validate_ptc(ptc::AbstractPTCConfig, ctx::String)
    if ptc isa SwitchedEvolutionRelaxationConfig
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
    end
    return nothing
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

    _validate_ptc(sol.nonlinear_solver.ptc, "solver.nonlinear_solver.ptc")

    ls = sol.nonlinear_solver.line_search
    if ls isa BacktrackingLineSearchConfig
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

    adj = sol.adjoint
    uppercase(adj.solver) in ("GMRES", "BICGSTAB") ||
        throw(
            ConfigError(
            "`solver.adjoint.solver` must be \"GMRES\" or \"BiCGSTAB\", got \"$(adj.solver)\".",
        ),
        )
    adj.restart >= 1 || throw(ConfigError("`solver.adjoint.restart` must be >= 1."))
    adj.max_iterations >= 1 ||
        throw(ConfigError("`solver.adjoint.max_iterations` must be >= 1."))
    adj.tolerance > 0.0 || throw(ConfigError("`solver.adjoint.tolerance` must be > 0."))
    adj.ptc_max_steps >= 1 ||
        throw(ConfigError("`solver.adjoint.ptc_max_steps` must be >= 1."))
    0.0 < adj.ptc_inner_rtol < 1.0 ||
        throw(ConfigError("`solver.adjoint.ptc_inner_rtol` must be in (0, 1)."))
    if adj.ptc !== nothing
        _validate_ptc(adj.ptc, "solver.adjoint.ptc")
    end

    sol.nonlinear_solver.max_iterations >= 1 ||
        throw(ConfigError("Nonlinear solver max_iterations must be >= 1."))
    cfg.output.print_interval >= 1 ||
        throw(ConfigError("`output.print_interval` must be >= 1."))
    cfg.output.monitor_interval >= 1 ||
        throw(ConfigError("`output.monitor_interval` must be >= 1."))
    cfg.output.header_interval >= 0 ||
        throw(ConfigError("`output.header_interval` must be >= 0."))

    _validate_monitors(cfg.monitors)

    if has_adjoint_monitors(cfg)
        for bc in phys.boundary_conditions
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

function _has_nonsmooth_dependency(
        name::String,
        by_name::Dict{String, AbstractMonitorConfig},
        cache::Dict{String, Bool},
        visiting::Set{String}
)::Bool
    haskey(cache, name) && return cache[name]
    if name in visiting
        throw(ConfigError("Circular dependency detected among composite monitors involving \"$name\"."))
    end
    m = by_name[name]
    res = if m isa CompositeMonitorConfig
        push!(visiting, name)
        any_ns = false
        for op in m.operands
            haskey(by_name, op) ||
                throw(ConfigError("Composite monitor \"$name\" references unknown monitor \"$op\"."))
            if _has_nonsmooth_dependency(op, by_name, cache, visiting)
                any_ns = true
            end
        end
        delete!(visiting, name)
        any_ns
    else
        m.monitor_type in _NONSMOOTH_MONITOR_TYPES
    end
    cache[name] = res
    return res
end

function _validate_monitors(monitors::Vector{AbstractMonitorConfig})
    by_name = Dict{String, AbstractMonitorConfig}()
    for m in monitors
        isempty(strip(m.name)) && throw(ConfigError("Monitor name must be non-empty."))
        if haskey(by_name, m.name)
            throw(ConfigError("Duplicate monitor name \"$(m.name)\"."))
        end
        by_name[m.name] = m

        if m isa SurfaceMonitorConfig
            isempty(m.patch_names) &&
                throw(ConfigError("Surface monitor \"$(m.name)\" requires non-empty `patch_name`."))
            if !(m.monitor_type in ("mass_flow", "force")) && m.field === nothing
                throw(ConfigError("Monitor \"$(m.name)\" of type \"$(m.monitor_type)\" requires `field`."))
            end
            if m.monitor_type == "force" && norm(m.direction) <= 0.0
                throw(ConfigError("Force monitor \"$(m.name)\" requires a non-zero `direction` vector."))
            end
            m.ks_rho > 0.0 ||
                throw(ConfigError("Monitor \"$(m.name)\" `ks_rho` must be > 0."))
            if m.adjoint && (m.monitor_type in _NONSMOOTH_MONITOR_TYPES)
                throw(
                    ConfigError(
                    "Monitor \"$(m.name)\" uses non-smooth reduction \"$(m.monitor_type)\" which does not support `adjoint: true` (use `surface_ks_min` or `surface_ks_max` instead).",
                ),
                )
            end
        elseif m isa VolumeMonitorConfig
            m.ks_rho > 0.0 ||
                throw(ConfigError("Monitor \"$(m.name)\" `ks_rho` must be > 0."))
            if m.adjoint && (m.monitor_type in _NONSMOOTH_MONITOR_TYPES)
                throw(
                    ConfigError(
                    "Monitor \"$(m.name)\" uses non-smooth reduction \"$(m.monitor_type)\" which does not support `adjoint: true` (use `volume_ks_min` or `volume_ks_max` instead).",
                ),
                )
            end
        elseif m isa CompositeMonitorConfig
            if m.monitor_type == "linear_combination"
                isempty(m.operands) &&
                    throw(ConfigError("Composite monitor \"$(m.name)\" requires at least 1 operand."))
                length(m.weights) == length(m.operands) ||
                    throw(ConfigError("Composite monitor \"$(m.name)\" `weights` length must match `operands`."))
            elseif m.monitor_type == "ratio"
                length(m.operands) == 2 ||
                    throw(ConfigError("Ratio monitor \"$(m.name)\" requires exactly 2 operands (numerator, denominator)."))
            elseif m.monitor_type == "product"
                length(m.operands) >= 2 ||
                    throw(ConfigError("Product monitor \"$(m.name)\" requires at least 2 operands."))
            elseif m.monitor_type == "power"
                length(m.operands) == 1 ||
                    throw(ConfigError("Power monitor \"$(m.name)\" requires exactly 1 operand."))
                isfinite(m.exponent) ||
                    throw(ConfigError("Power monitor \"$(m.name)\" `exponent` must be finite."))
            elseif m.monitor_type == "abs"
                length(m.operands) == 1 ||
                    throw(ConfigError("Abs monitor \"$(m.name)\" requires exactly 1 operand."))
            end
        end
    end

    # Verify acyclic DAG and reject adjoint=true if any transitive dependency is non-smooth.
    ns_cache = Dict{String, Bool}()
    visiting = Set{String}()
    for m in monitors
        is_ns = _has_nonsmooth_dependency(m.name, by_name, ns_cache, visiting)
        if m isa CompositeMonitorConfig && m.adjoint && is_ns
            throw(
                ConfigError(
                "Composite monitor \"$(m.name)\" enables `adjoint: true` while depending on a non-smooth min/max monitor (replace min/max dependencies with KS variants).",
            ),
            )
        end
    end
    return nothing
end

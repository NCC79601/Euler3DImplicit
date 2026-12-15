using Test
using Euler3DImplicit: SVector, parse_monitors

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) ||
    include(joinpath(@__DIR__, "..", "test_resources.jl"))

# Define a dummy subtype in test scope to verify automatic subtype discovery.
struct DummyTestLimiter <: AbstractLimiter
    alpha::Float64
end
Euler3DImplicit.config_name(::Type{DummyTestLimiter}) = "dummy_test"
function Euler3DImplicit.from_config(::Type{DummyTestLimiter}, dict::AbstractDict)
    DummyTestLimiter(Euler3DImplicit.parse_float(get(dict, "alpha", 0.25), "alpha"))
end

struct TestCustomKineticField <: AbstractFieldQuantity end
Euler3DImplicit.config_name(::Type{TestCustomKineticField}) = "test_custom_kinetic"
function Euler3DImplicit.from_config(::Type{TestCustomKineticField}, ::AbstractDict)
    TestCustomKineticField()
end
@inline function Euler3DImplicit.evaluate_field(
        ::TestCustomKineticField, W::SVector{5, T}, ::SVector{3, T}, ::GasProperties
) where {T}
    return T(0.5) * (W[2]^2 + W[3]^2 + W[4]^2)
end
function Euler3DImplicit.field_reference_scale(::TestCustomKineticField, ref::ReferenceScales)
    ref.u_ref^2
end
Euler3DImplicit.field_unit(::TestCustomKineticField) = "J/kg"

@testset "Extensible Config System" begin
    @testset "Subtype Auto-Discovery" begin
        limiter_names = available_names(AbstractLimiter)
        @test "Nishikawa_R3" in limiter_names
        @test "none" in limiter_names
        @test "dummy_test" in limiter_names

        parsed = Euler3DImplicit.parse_component(
            AbstractLimiter,
            "dummy_test",
            Dict("alpha" => "0.5");
            field = "test.limiter"
        )
        @test parsed isa DummyTestLimiter
        @test parsed.alpha ≈ 0.5

        err = try
            Euler3DImplicit.resolve_type(
                AbstractLimiter,
                "nonexistent_limiter";
                field = "physics.limiter.type"
            )
            nothing
        catch e
            e
        end
        @test err isa ConfigError
        msg = sprint(showerror, err)
        @test occursin("Nishikawa_R3", msg)
        @test occursin("dummy_test", msg)
    end

    @testset "Bump Channel Flow YAML Loading" begin
        cfg = load_config(BUMP_FLOW_CONFIG)

        @test cfg.metadata.name == "bump_channel_flow"
        @test length(cfg.mesh.zones) == 1
        zone = cfg.mesh.zones[1]
        @test zone.name == "fluid_domain"
        @test zone.reader isa StarCGNSReader
        @test zone.unit == "m"
        @test zone.unit_scale == 1.0
        @test isfile(zone.mesh_file)

        @test length(cfg.mesh.interfaces) == 1
        iface = cfg.mesh.interfaces[1]
        @test iface isa TranslationalPeriodicConfig
        @test iface.pitch === nothing
        @test iface.side_a.patch_names == ["FlowDomain.PeriodicHigh"]
        @test iface.side_b.patch_names == ["FlowDomain.PeriodicLow"]

        @test cfg.physics.equation isa EulerEquation
        @test cfg.physics.fluid isa IdealAir
        @test cfg.physics.fluid.γ == 1.4
        @test cfg.physics.accuracy_order == 2
        @test cfg.physics.limiter isa NishikawaR3Limiter

        bcs = cfg.physics.boundary_conditions
        @test length(bcs) == 3
        @test bcs[1] isa InletBC
        @test bcs[1].total_pressure ≈ 101325.0
        @test bcs[1].total_temperature ≈ 300.0
        @test bcs[1].direction_method == "normal_to_patch"
        @test bcs[2] isa OutletBC
        @test bcs[2].static_pressure ≈ 80000.0
        @test bcs[2].backflow_temperature ≈ 288.15
        @test bcs[3] isa SlipWallBC
        @test bcs[3].patch_names == ["FlowDomain.Wall", "FlowDomain.Wall_bump"]

        @test cfg.physics.initial_conditions isa UniformIC
        @test cfg.physics.initial_conditions.velocity == SVector(0.0, 0.0, 0.0)
        @test cfg.physics.initial_conditions.pressure ≈ 101325.0
        @test cfg.physics.initial_conditions.temperature ≈ 300.0

        @test cfg.solver.parallel.processes == 4
        @test cfg.solver.linear_solver.backend isa JuliaNativeBackend
        @test cfg.solver.linear_solver.preconditioner isa ILUPreconditionerConfig
        @test cfg.solver.linear_solver.preconditioner.fillin_level == 0
        @test cfg.solver.linear_solver.preconditioner.ras_overlap == 0
        @test cfg.solver.linear_solver.convergence_criteria isa EisenstatWalkerCriterion
        @test cfg.solver.linear_solver.convergence_criteria.η_init ≈ 0.1
        @test cfg.solver.linear_solver.convergence_criteria.η_max ≈ 0.1
        @test cfg.solver.linear_solver.convergence_criteria.η_min ≈ 1.0e-6
        @test cfg.solver.nonlinear_solver.ptc isa SwitchedEvolutionRelaxationConfig
        @test cfg.solver.nonlinear_solver.ptc.cfl_init ≈ 0.5
        @test cfg.solver.nonlinear_solver.ptc.cfl_max ≈ 1.0e6
        @test cfg.solver.nonlinear_solver.ptc.min_growth_factor ≈ 1.0
        @test cfg.solver.nonlinear_solver.line_search isa BacktrackingLineSearchConfig
        @test cfg.solver.nonlinear_solver.line_search.use_quadratic_model == true
        @test cfg.solver.nonlinear_solver.line_search.max_rel_change ≈ 0.5
        @test cfg.solver.nonlinear_solver.preconditioner_lagging isa AdaptiveLagging
        @test cfg.solver.nonlinear_solver.first_order_startup.enabled == true
        @test cfg.solver.nonlinear_solver.first_order_startup.max_iterations == 30
        @test cfg.solver.nonlinear_solver.first_order_startup.cfl_max ≈ 50.0
        @test !cfg.solver.nonlinear_solver.limiter_freezing.enabled
        @test cfg.solver.nonlinear_solver.convergence_criteria.value ≈ 1.0e-10
        @test cfg.output.write_vtk == true
        @test cfg.output.vtk_prefix == "bump_channel_flow"
        @test cfg.output.header_interval == 50
        @test cfg.output.terminal_plot == true
    end

    @testset "Sprint 5.2 Extended Config Components" begin
        lag = Euler3DImplicit.parse_component(
            AbstractPreconditionerLagging,
            "adaptive",
            Dict("max_interval" => 8, "gmres_ratio_threshold" => 1.8,
                "gmres_abs_threshold" => 35, "cfl_ratio_threshold" => 2.5);
            field = "test.lagging"
        )
        @test lag isa AdaptiveLagging
        @test lag.max_interval == 8
        @test lag.gmres_ratio_threshold ≈ 1.8
        @test lag.gmres_abs_threshold == 35
        @test lag.cfl_ratio_threshold ≈ 2.5

        ew = Euler3DImplicit.parse_component(
            AbstractConvergenceCriterion,
            "eisenstat_walker",
            Dict{String, Any}();
            field = "test.cc"
        )
        @test ew isa EisenstatWalkerCriterion
        @test ew.η_init ≈ 0.1 && ew.η_max ≈ 0.5 && ew.η_min ≈ 1.0e-12

        lf = LimiterFreezingConfig(Dict(
            "enabled" => true, "residual_threshold" => 1e-4, "min_iterations" => 15))
        @test lf.enabled && lf.residual_threshold ≈ 1e-4 && lf.min_iterations == 15

        fs_def = FirstOrderStartupConfig()
        @test !fs_def.enabled && fs_def.max_iterations == 50
        fs = FirstOrderStartupConfig(Dict(
            "enabled" => true, "max_iterations" => 25,
            "residual_threshold" => 2e-2, "cfl_max" => 30.0, "cfl_after_switch" => 1.5
        ))
        @test fs.enabled && fs.max_iterations == 25 &&
              fs.residual_threshold ≈ 2.0e-2 && fs.cfl_max ≈ 30.0 &&
              fs.cfl_after_switch ≈ 1.5

        out_avg = Euler3DImplicit.parse_component(
            AbstractBoundaryCondition,
            "outlet",
            Dict(
                "name" => "out",
                "patch_name" => ["Outlet"],
                "properties" => Dict(
                    "static_pressure" => 70e3,
                    "pressure_mode" => "average"
                )
            );
            field = "test.outlet"
        )
        @test out_avg isa OutletBC && out_avg.pressure_mode == "average"
    end

    @testset "Validation & Error Reporting" begin
        @test Euler3DImplicit.unit_to_meters("mm") ≈ 1.0e-3
        @test_throws ConfigError Euler3DImplicit.unit_to_meters("parsec")
        @test Euler3DImplicit.parse_float("80e3", "p") ≈ 80000.0
        @test_throws ConfigError Euler3DImplicit.parse_float("not_a_number", "p")
    end

    @testset "Monitors & Adjoint Solver Configuration" begin
        adj_def = AdjointSolverConfig()
        @test adj_def.solver == "GMRES"
        @test adj_def.restart == 100
        @test adj_def.max_iterations == 500
        @test adj_def.tolerance ≈ 1.0e-10
        @test adj_def.export_vtk
        @test adj_def.derivative_file == "adjoint_derivatives"
        @test adj_def.ptc === nothing
        @test adj_def.ptc_max_steps == 50
        @test adj_def.ptc_inner_rtol ≈ 1.0e-2
        @test !hasproperty(adj_def, :enabled)

        out_def = OutputConfig()
        @test endswith(out_def.history_file, "solver_history.csv")
        @test endswith(out_def.monitor_file, "monitor_history.csv")

        # Legacy `ptc_cfl` shorthand remains backwards-compatible
        adj_cfg = AdjointSolverConfig(Dict(
            "restart" => 60,
            "max_iterations" => 250,
            "tolerance" => 1e-8,
            "export_vtk" => false,
            "vtk_prefix" => "adj_custom",
            "derivative_file" => "deriv",
            "ptc_cfl" => 1e4
        ))
        @test adj_cfg.solver == "GMRES"
        @test adj_cfg.restart == 60 && adj_cfg.max_iterations == 250
        @test adj_cfg.tolerance ≈ 1.0e-8 && !adj_cfg.export_vtk
        @test adj_cfg.vtk_prefix == "adj_custom" && adj_cfg.derivative_file == "deriv"
        @test adj_cfg.ptc isa SwitchedEvolutionRelaxationConfig
        @test adj_cfg.ptc.cfl_init ≈ 1.0e4

        # Structured `solver.adjoint.ptc` mapping + BiCGSTAB solver
        adj_ser = AdjointSolverConfig(Dict(
            "solver" => "BiCGSTAB",
            "max_iterations" => 300,
            "tolerance" => 1e-9,
            "ptc_max_steps" => 35,
            "ptc_inner_rtol" => 5e-3,
            "ptc" => Dict(
                "method" => "switched_evolution_relaxation",
                "CFL_init" => 20.0,
                "CFL_min" => 1.0,
                "CFL_max" => 1e10,
                "beta" => 1.2,
                "shrink_on_failure" => 0.5,
                "max_growth_factor" => 8.0
            )
        ))
        @test adj_ser.solver == "BiCGSTAB"
        @test adj_ser.ptc_max_steps == 35 && adj_ser.ptc_inner_rtol ≈ 5.0e-3
        @test adj_ser.ptc isa SwitchedEvolutionRelaxationConfig
        @test adj_ser.ptc.cfl_init ≈ 20.0 && adj_ser.ptc.cfl_max ≈ 1.0e10 &&
              adj_ser.ptc.β ≈ 1.2

        mons = parse_monitors([
            Dict(
                "name" => "p0_out",
                "type" => "mass_flow_average",
                "field" => "total_pressure",
                "patch_name" => ["FlowDomain.Outlet"],
                "adjoint" => true
            ),
            Dict(
                "name" => "p0_in",
                "type" => "mass_flow_average",
                "field" => "total_pressure",
                "patch_name" => ["FlowDomain.Inlet"]
            ),
            Dict(
                "name" => "drag",
                "type" => "force",
                "patch_name" => ["FlowDomain.Wall_bump"],
                "direction" => [0.0, 0.0, 2.0],
                "adjoint" => true
            ),
            Dict(
                "name" => "max_mach",
                "type" => "volume_ks_max",
                "field" => "mach",
                "ks_rho" => 80.0,
                "adjoint" => true
            ),
            Dict(
                "name" => "pr",
                "type" => "ratio",
                "numerator" => "p0_out",
                "denominator" => "p0_in",
                "adjoint" => true
            ),
            Dict(
                "name" => "inlet_mdot_raw",
                "type" => "mass_flow",
                "patch_name" => ["FlowDomain.Inlet"],
                "output" => false
            ),
            Dict(
                "name" => "inlet_mdot",
                "type" => "abs",
                "operand" => "inlet_mdot_raw"
            )
        ])
        @test length(mons) == 7
        @test mons[1] isa SurfaceMonitorConfig && mons[1].field isa TotalPressureField &&
              mons[1].output
        @test mons[3] isa SurfaceMonitorConfig && mons[3].direction ≈ [0.0, 0.0, 1.0]
        @test mons[4] isa VolumeMonitorConfig && mons[4].ks_rho ≈ 80.0
        @test mons[5] isa CompositeMonitorConfig && mons[5].operands == ["p0_out", "p0_in"]
        @test !mons[6].output
        @test mons[7] isa CompositeMonitorConfig && mons[7].monitor_type == "abs" &&
              mons[7].operands == ["inlet_mdot_raw"] && mons[7].output

        base_cfg = load_config(BUMP_FLOW_CONFIG)
        @test !has_adjoint_monitors(base_cfg)
        cfg_with_mon = SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver,
            base_cfg.output, mons
        )
        validate_config(cfg_with_mon)
        @test has_adjoint_monitors(cfg_with_mon)

        # Validate structured BiCGSTAB + SER adjoint config and invalid adjoint solver / PTC settings
        sol_ser = SolverConfig(
            base_cfg.solver.parallel,
            base_cfg.solver.linear_solver,
            base_cfg.solver.nonlinear_solver,
            adj_ser
        )
        validate_config(SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, sol_ser,
            base_cfg.output, mons
        ))
        adj_bad_solver = AdjointSolverConfig(Dict("solver" => "LGMRES"))
        @test_throws ConfigError validate_config(SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics,
            SolverConfig(
                base_cfg.solver.parallel, base_cfg.solver.linear_solver,
                base_cfg.solver.nonlinear_solver, adj_bad_solver
            ),
            base_cfg.output, mons
        ))
        adj_bad_rtol = AdjointSolverConfig(Dict("ptc_inner_rtol" => 1.5))
        @test_throws ConfigError validate_config(SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics,
            SolverConfig(
                base_cfg.solver.parallel, base_cfg.solver.linear_solver,
                base_cfg.solver.nonlinear_solver, adj_bad_rtol
            ),
            base_cfg.output, mons
        ))

        # S9-01: Emit @warn when average outlet BC is combined with adjoint monitors
        bcs_avg = AbstractBoundaryCondition[bc isa OutletBC ?
                                            OutletBC(
                                                bc.name, bc.patch_names,
                                                bc.static_pressure,
                                                bc.backflow_temperature, "average"
                                            ) : bc
                                            for bc in base_cfg.physics.boundary_conditions]
        phys_avg = PhysicsConfig(
            base_cfg.physics.equation,
            base_cfg.physics.fluid,
            base_cfg.physics.reference_state,
            base_cfg.physics.accuracy_order,
            base_cfg.physics.gradient,
            base_cfg.physics.flux,
            base_cfg.physics.limiter,
            bcs_avg,
            base_cfg.physics.initial_conditions
        )
        cfg_avg_adj = SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, phys_avg, base_cfg.solver,
            base_cfg.output, mons
        )
        @test_logs (:warn, r"pressure_mode: average"i) validate_config(cfg_avg_adj)

        # Non-smooth min/max cannot enable adjoint=true (direct or transitive)
        ns_mon = parse_monitors([
            Dict("name" => "m_max", "type" => "volume_max", "field" => "mach", "adjoint" =>
            true)
        ])
        @test_throws ConfigError validate_config(SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver,
            base_cfg.output, ns_mon
        ))

        trans_ns = parse_monitors([
            Dict("name" => "m_min", "type" => "surface_min", "field" => "pressure", "patch_name" =>
                ["Inlet"]),
            Dict("name" => "scaled", "type" => "power", "operand" => "m_min",
                "exponent" => 2.0, "adjoint" => true)
        ])
        @test_throws ConfigError validate_config(SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver,
            base_cfg.output, trans_ns
        ))

        # Cycle detection & unknown field / monitor errors
        cyc = parse_monitors([
            Dict("name" => "a", "type" => "ratio", "operands" => ["b", "b"]),
            Dict("name" => "b", "type" => "power", "operand" => "a", "exponent" => 1.0)
        ])
        @test_throws ConfigError validate_config(SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver,
            base_cfg.output, cyc
        ))
        @test_throws ConfigError parse_monitors([
            Dict("name" => "bad_f", "type" => "volume_average", "field" => "nonexistent_field")
        ])
        custom_mon = parse_monitors([
            Dict("name" => "ke_test", "type" => "volume_average",
            "field" => "test_custom_kinetic")
        ])
        @test custom_mon[1].field isa TestCustomKineticField

        # Invalid abs with != 1 operand
        abs_bad = parse_monitors([
            Dict("name" => "x1", "type" => "volume_average", "field" => "mach", "output" =>
                false),
            Dict("name" => "bad_abs", "type" => "abs", "operands" => ["x1", "x1"])
        ])
        @test_throws ConfigError validate_config(SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver,
            base_cfg.output, abs_bad
        ))
    end

    @testset "Constrained-PTC min_growth_factor & Example Config Schema Smoke" begin
        ptc_default = Euler3DImplicit.parse_component(
            AbstractPTCConfig,
            "switched_evolution_relaxation",
            Dict{String, Any}();
            field = "ptc.method"
        )
        @test ptc_default.min_growth_factor ≈ 1.0

        ptc_ramp = Euler3DImplicit.parse_component(
            AbstractPTCConfig,
            "switched_evolution_relaxation",
            Dict{String, Any}("min_growth_factor" => 1.4, "max_growth_factor" => 10.0);
            field = "ptc.method"
        )
        @test ptc_ramp.min_growth_factor ≈ 1.4

        base_cfg = load_config(BUMP_FLOW_CONFIG)
        for bad_ptc in (
            SwitchedEvolutionRelaxationConfig(0.5, 0.1, 1.0e6, 1.0, 0.5, 10.0, 0.9),
            SwitchedEvolutionRelaxationConfig(0.5, 0.1, 1.0e6, 1.0, 0.5, 5.0, 6.0)
        )
            nl_bad = NonlinearSolverConfig(
                bad_ptc,
                base_cfg.solver.nonlinear_solver.line_search,
                base_cfg.solver.nonlinear_solver.preconditioner_lagging,
                base_cfg.solver.nonlinear_solver.limiter_freezing,
                base_cfg.solver.nonlinear_solver.first_order_startup,
                base_cfg.solver.nonlinear_solver.convergence_criteria,
                base_cfg.solver.nonlinear_solver.max_iterations
            )
            sol_bad = SolverConfig(
                base_cfg.solver.parallel,
                base_cfg.solver.linear_solver,
                nl_bad,
                base_cfg.solver.adjoint
            )
            @test_throws ConfigError validate_config(SimulationConfig(
                base_cfg.metadata, base_cfg.mesh, base_cfg.physics, sol_bad,
                base_cfg.output, base_cfg.monitors
            ))
        end

        for case_dir in sort(readdir(EXAMPLES_DIR; join = true))
            isdir(case_dir) || continue
            for f in sort(readdir(case_dir; join = true))
                endswith(f, "_config.yml") || continue
                ex_cfg = load_config(f)
                @test ex_cfg isa SimulationConfig
            end
        end

        @test occursin("SimulationConfig(", sprint(show, base_cfg))
        @test validate_component(base_cfg.output) === nothing
        @test_throws ConfigError validate_component(OutputConfig(; print_interval = 0))
        @test_throws ConfigError validate_component(
            SwitchedEvolutionRelaxationConfig(; cfl_init = -1.0)
        )
    end
end

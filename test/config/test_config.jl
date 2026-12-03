using Test
using Euler3DImplicit: SVector

# Define a dummy subtype in test scope to verify automatic subtype discovery.
struct DummyTestLimiter <: AbstractLimiter
    alpha::Float64
end
Euler3DImplicit.config_name(::Type{DummyTestLimiter}) = "dummy_test"
function Euler3DImplicit.from_config(::Type{DummyTestLimiter}, dict::AbstractDict)
    DummyTestLimiter(Euler3DImplicit.parse_float(get(dict, "alpha", 0.25), "alpha"))
end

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
        cfg_path = joinpath(
            @__DIR__,
            "..",
            "..",
            "examples",
            "bump_channel_flow",
            "bump_channel_flow_config.yml"
        )
        cfg = load_config(cfg_path)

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
        @test cfg.solver.nonlinear_solver.line_search isa BacktrackingLineSearchConfig
        @test cfg.solver.nonlinear_solver.line_search.use_quadratic_model == true
        @test cfg.solver.nonlinear_solver.line_search.μ_rise ≈ 1.5
        @test cfg.solver.nonlinear_solver.line_search.cfl_ref ≈ 10.0
        @test cfg.solver.nonlinear_solver.line_search.nonmonotone_window == 5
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
        @test ew.η_init ≈ 0.1 && ew.η_max ≈ 0.1 && ew.η_min ≈ 1.0e-6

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
                    "pressure_mode" => "average",
                    "profile_blend" => 0.15
                )
            );
            field = "test.outlet"
        )
        @test out_avg isa OutletBC && out_avg.pressure_mode == "average" &&
              out_avg.profile_blend ≈ 0.15
    end

    @testset "Validation & Error Reporting" begin
        @test Euler3DImplicit.unit_to_meters("mm") ≈ 1.0e-3
        @test_throws ConfigError Euler3DImplicit.unit_to_meters("parsec")
        @test Euler3DImplicit.parse_float("80e3", "p") ≈ 80000.0
        @test_throws ConfigError Euler3DImplicit.parse_float("not_a_number", "p")
    end
end

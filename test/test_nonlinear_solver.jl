using Test
using Euler3DImplicit: MPI, SVector, _kelley_quadratic_step, _should_rebuild_preconditioner

@testset "Nonlinear Solver: PTC, Globalization, Logger & Steady Solve" begin
    @testset "Switched Evolution Relaxation (SER) CFL" begin
        ptc = SwitchedEvolutionRelaxationConfig(0.5, 0.1, 1.0e6, 1.0, 0.5, 10.0)
        @test initial_cfl(ptc) ≈ 0.5
        @test update_cfl(ptc, 1.0, 0.5, 1.0) ≈ 2.0
        # Growth capped by max_growth_factor
        @test update_cfl(ptc, 2.0, 1.0e-5, 1.0) ≈ 20.0
        # Clamped at CFL_max and CFL_min
        @test update_cfl(ptc, 5.0e5, 0.1, 1.0) ≈ 1.0e6
        @test update_cfl(ptc, 0.2, 2.0, 1.0) ≈ 0.1
        @test shrink_cfl(ptc, 1.0) ≈ 0.5
        @test shrink_cfl(ptc, 0.15) ≈ 0.1
    end

    @testset "Kelley 3-Point Quadratic Step & Residual Norms" begin
        # Exact parabola ϕ(α) = (α - 0.3)^2 + 1.0 => ϕ0 = 1.09
        ϕ(α) = (α - 0.3)^2 + 1.0
        α_q = _kelley_quadratic_step(1.0, ϕ(1.0), 0.5, ϕ(0.5), ϕ(0.0), 0.1, 0.5)
        @test α_q !== nothing
        # Clamped into [σ_min * α2, σ_max * α2] = [0.05, 0.25]
        @test α_q ≈ 0.25

        α_unclamped = _kelley_quadratic_step(1.0, ϕ(1.0), 0.8, ϕ(0.8), ϕ(0.0), 0.1, 0.5)
        @test α_unclamped !== nothing && α_unclamped ≈ 0.3

        # Concave parabola returns `nothing`
        @test _kelley_quadratic_step(1.0, 0.5, 0.5, 2.0, 1.0, 0.1, 0.5) === nothing
        # Non-finite input returns `nothing`
        @test _kelley_quadratic_step(1.0, Inf, 0.5, 1.0, 1.0, 0.1, 0.5) === nothing

        R_mat = Float64[1.0 2.0; 0.0 3.0; 4.0 0.0; 0.0 0.0; 3.0 4.0]
        norm_g, eq = compute_residual_norms(R_mat, 2, MPI.COMM_NULL)
        @test eq[1] ≈ sqrt(5.0)
        @test eq[2] ≈ 3.0
        @test eq[3] ≈ 4.0
        @test eq[4] == 0.0
        @test eq[5] ≈ 5.0
        @test norm_g ≈ sqrt(5.0 + 9.0 + 16.0 + 25.0)

        gas = GasProperties(1.4, 1.0)
        U_ok = hcat(
            Vector(primitive_to_conservative(SVector(1.0, 0.2, 0.0, 0.0, 1.0), gas)),
            Vector(primitive_to_conservative(SVector(0.8, 0.0, 0.1, 0.0, 0.7), gas))
        )
        @test check_state_positivity(U_ok, 2, gas, MPI.COMM_NULL)
        U_bad = copy(U_ok)
        U_bad[1, 2] = -0.1
        @test !check_state_positivity(U_bad, 2, gas, MPI.COMM_NULL)
    end

    @testset "Preconditioner Lagging Policy & Logger Outputs" begin
        lag = FixedIntervalLagging(5)
        r_ok = LinearSolveResult(true, 10, 1.0e-5, 1.0e-5, 10)
        r_bad = LinearSolveResult(false, 100, 1.0e-1, 1.0e-1, 100)
        @test _should_rebuild_preconditioner(lag, 1, 0, 0.5, 0.5, r_ok, 1000, false)
        @test !_should_rebuild_preconditioner(lag, 3, 1, 0.7, 0.5, r_ok, 1000, false)
        @test _should_rebuild_preconditioner(lag, 6, 1, 0.7, 0.5, r_ok, 1000, false)
        @test _should_rebuild_preconditioner(lag, 3, 1, 1.2, 0.5, r_ok, 1000, false)
        @test _should_rebuild_preconditioner(lag, 3, 1, 0.6, 0.5, r_bad, 1000, false)
        @test _should_rebuild_preconditioner(NoLagging(), 3, 1, 0.6, 0.5, r_ok, 1000, false)

        cfg_path = joinpath(
            @__DIR__, "..", "examples", "bump_channel_flow", "bump_channel_flow_config.yml"
        )
        base_cfg = load_config(cfg_path)
        mktempdir() do tmp
            out_cfg = OutputConfig(
                tmp,
                "test_case",
                false,
                joinpath(tmp, "solver.log"),
                joinpath(tmp, "residuals.csv"),
                true,
                joinpath(tmp, "convergence.html"),
                1,
                true
            )
            test_cfg = SimulationConfig(
                base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver, out_cfg
            )
            logger = ResidualLogger(test_cfg, MPI.COMM_NULL; print_stdout = false)
            Euler3DImplicit.log_header!(logger, 1, 100)
            eq0 = SVector(1.0, 0.5, 0.2, 0.1, 2.0)
            e0 = NonlinearHistoryEntry(0, 0.5, 1.0, 1.0, eq0, 0.0, 0, 0, false, 0.01)
            e1 = NonlinearHistoryEntry(1, 0.5, 0.1, 0.1, 0.1 .* eq0, 1.0, 5, 6, true, 0.05)
            e2 = NonlinearHistoryEntry(
                2, 5.0, 1.0e-11, 1.0e-11, 1.0e-11 .* eq0, 1.0, 8, 9, true, 0.09)
            Euler3DImplicit.log_step!(logger, e0)
            Euler3DImplicit.log_step!(logger, e1)
            Euler3DImplicit.log_step!(logger, e2)
            res = NonlinearSolveResult(
                true, 2, 5.0, 1.0, 1.0e-11, 1.0e-11,
                1.0e-11 .* eq0, 13, 15, 2, 0.09, [e0, e1, e2]
            )
            Euler3DImplicit.finalize_logger!(logger, res)

            @test isfile(out_cfg.log_file)
            @test isfile(out_cfg.history_file)
            @test isfile(out_cfg.html_report)
            csv_lines = readlines(out_cfg.history_file)
            @test length(csv_lines) == 4
            html_txt = read(out_cfg.html_report, String)
            @test occursin("CONVERGED", html_txt)
            @test occursin("<svg", html_txt)
            braille = render_braille_residual_plot(res.history)
            @test occursin("Convergence Curve", braille)
        end
    end

    @testset "Line Search & End-to-End Serial bump_channel_flow" begin
        cfg_path = joinpath(
            @__DIR__, "..", "examples", "bump_channel_flow", "bump_channel_flow_config.yml"
        )
        cfg = load_config(cfg_path)
        mktempdir() do tmp
            sim = run_simulation(cfg, MPI.COMM_NULL; print_stdout = false, output_dir = tmp)
            res = sim.result
            @test res.converged
            @test res.final_rel_R <= 1.0e-10
            @test length(res.history) == res.n_iters + 1
            @test length(sim.vtk_files) == 1
            @test isfile(sim.vtk_files[1])
            @test filesize(sim.vtk_files[1]) > 0
            @test isfile(joinpath(tmp, "solver.log"))
            @test isfile(joinpath(tmp, "residuals.csv"))
            @test isfile(joinpath(tmp, "convergence.html"))

            bi = compute_boundary_integrals(sim.U, sim.disc)
            mdot_in = bi["inlet"].mass_flow
            mdot_out = bi["outlet"].mass_flow
            @test abs(mdot_in + mdot_out) / abs(mdot_in) < 1.0e-10
            @test bi["inlet"].mean_p0 ≈ 101325.0 rtol = 1.0e-3
            @test bi["inlet"].mean_T0 ≈ 300.0 rtol = 1.0e-3
            @test bi["outlet"].mean_p ≈ 80000.0 rtol = 1.0e-3
            @test bi["wall"].mass_flow == 0.0

            # Positivity rejection forces step shrinkage on an invalid ΔU.
            U_try = similar(sim.U)
            R_try = zeros(Float64, 5, sim.disc.n_owned)
            ΔU_bad = zeros(Float64, 5, sim.disc.n_owned)
            ΔU_bad[1, 1] = -10.0 * sim.U[1, 1]
            ws = ResidualWorkspace(sim.dmesh)
            ls_bad = BacktrackingLineSearchConfig(
                1.0, 0.4, 0.5, 3, 1.0e-4, 1.5, 10.0, 10, true, 0.1, 0.5)
            ls_out = line_search!(
                U_try, R_try, sim.U, ΔU_bad, sim.disc, ws, res.final_norm_R, 1.0, 1, ls_bad
            )
            @test !ls_out.accepted
        end
    end
end

using Test
using Euler3DImplicit: MPI, SVector, YAML, _kelley_quadratic_step,
                       _should_rebuild_preconditioner, _smooth_rise_factor,
                       check_state_positivity, check_state_update, compute_eq_ref_scales,
                       compute_residual_norms, initial_cfl, line_search!, query_memory_mib,
                       render_braille_adjoint_plot, render_braille_residual_plot,
                       shrink_cfl, update_cfl

@testset "Nonlinear Solver: PTC, Globalization, Logger & Steady Solve" begin
    @testset "Switched Evolution Relaxation (SER) & Step-Size CFL Coupling" begin
        ptc = SwitchedEvolutionRelaxationConfig(0.5, 0.1, 1.0e6, 1.0, 0.5, 10.0)
        @test initial_cfl(ptc) ≈ 0.5
        @test update_cfl(ptc, 1.0, 0.5, 1.0; α = 1.0, α_init = 1.0) ≈ 2.0
        @test update_cfl(ptc, 2.0, 1.0e-5, 1.0; α = 1.0, α_init = 1.0) ≈ 20.0
        @test update_cfl(ptc, 5.0e5, 0.1, 1.0; α = 1.0, α_init = 1.0) ≈ 1.0e6
        @test update_cfl(ptc, 0.2, 2.0, 1.0; α = 1.0, α_init = 1.0) ≈ 0.1
        # Step-size coupling: mild backtracking holds CFL; strong backtracking shrinks CFL
        @test update_cfl(ptc, 10.0, 0.5, 1.0; α = 0.5, α_init = 1.0) ≈ 10.0
        @test update_cfl(ptc, 10.0, 0.5, 1.0; α = 0.25, α_init = 1.0) ≈ 5.0
        @test shrink_cfl(ptc, 1.0) ≈ 0.5
        @test shrink_cfl(ptc, 0.15) ≈ 0.1
    end

    @testset "Kelley Quadratic Step, Smooth Rise, Norms & State Checks" begin
        ϕ(α) = (α - 0.3)^2 + 1.0
        α_q = _kelley_quadratic_step(1.0, ϕ(1.0), 0.5, ϕ(0.5), ϕ(0.0), 0.1, 0.5)
        @test α_q !== nothing && α_q ≈ 0.25

        α_unclamped = _kelley_quadratic_step(1.0, ϕ(1.0), 0.8, ϕ(0.8), ϕ(0.0), 0.1, 0.5)
        @test α_unclamped !== nothing && α_unclamped ≈ 0.3

        @test _kelley_quadratic_step(1.0, 0.5, 0.5, 2.0, 1.0, 0.1, 0.5) === nothing
        @test _kelley_quadratic_step(1.0, Inf, 0.5, 1.0, 1.0, 0.1, 0.5) === nothing

        ls_cfg = BacktrackingLineSearchConfig(1.0, 1.0e-4, 0.5, 10)
        @test _smooth_rise_factor(ls_cfg, 0.0) ≈ 1.5
        @test _smooth_rise_factor(ls_cfg, 10.0) ≈ 1.0 + 0.5 * exp(-1.0)
        @test _smooth_rise_factor(ls_cfg, 30.0) < 1.0001

        R_mat = Float64[1.0 2.0; 0.0 3.0; 4.0 0.0; 0.0 0.0; 3.0 4.0]
        norm_g, eq = compute_residual_norms(R_mat, 2, MPI.COMM_NULL)
        @test eq[1] ≈ sqrt(5.0) && eq[2] ≈ 3.0 && eq[3] ≈ 4.0 && eq[4] == 0.0 && eq[5] ≈ 5.0
        @test norm_g ≈ sqrt(55.0)

        # Unified momentum scale avoids x/y artificial 1e+11 jump from 1e-17 zeros
        eq0_zero_xy = SVector(5.0e-4, 6.0e-17, 6.0e-17, 6.5e-4, 1.8e-3)
        sc = compute_eq_ref_scales(eq0_zero_xy, Euler3DImplicit.norm(eq0_zero_xy))
        @test sc[2] ≈ sc[3] && sc[3] ≈ sc[4]
        @test sc[2] ≈ 6.5e-4 atol = 1.0e-10

        gas = GasProperties(1.4, 1.0)
        U_ok = hcat(
            Vector(primitive_to_conservative(SVector(1.0, 0.2, 0.0, 0.0, 1.0), gas)),
            Vector(primitive_to_conservative(SVector(0.8, 0.0, 0.1, 0.0, 0.7), gas))
        )
        @test check_state_positivity(U_ok, 2, gas, MPI.COMM_NULL)
        @test check_state_update(U_ok, U_ok, 2, gas, 0.5, MPI.COMM_NULL)

        U_drop = copy(U_ok)
        U_drop[1, 1] = 0.4 * U_ok[1, 1]
        U_drop[5, 1] = 0.4 * U_ok[5, 1]
        @test check_state_positivity(U_drop, 2, gas, MPI.COMM_NULL)
        @test !check_state_update(U_drop, U_ok, 2, gas, 0.5, MPI.COMM_NULL)
    end

    @testset "Preconditioner Lagging Policy & Logger Telemetry" begin
        r_ok = LinearSolveResult(true, 10, 1.0e-5, 1.0e-5, 10)
        r_deg = LinearSolveResult(true, 45, 1.0e-5, 1.0e-5, 45)
        r_bad = LinearSolveResult(false, 100, 1.0e-1, 1.0e-1, 100)

        lag_fix = FixedIntervalLagging(5)
        @test _should_rebuild_preconditioner(lag_fix, 1, 0, 0.5, 0.5, r_ok, 10, 1000, false)
        @test !_should_rebuild_preconditioner(
            lag_fix, 3, 1, 0.7, 0.5, r_ok, 10, 1000, false)
        @test !_should_rebuild_preconditioner(
            lag_fix, 3, 1, 2.0, 0.5, r_deg, 10, 1000, false)
        @test _should_rebuild_preconditioner(lag_fix, 6, 1, 0.7, 0.5, r_ok, 10, 1000, false)
        @test _should_rebuild_preconditioner(
            lag_fix, 3, 1, 0.7, 0.5, r_bad, 10, 1000, false)
        @test _should_rebuild_preconditioner(lag_fix, 3, 1, 0.7, 0.5, r_ok, 10, 1000, true)
        @test _should_rebuild_preconditioner(
            NoLagging(), 3, 1, 0.6, 0.5, r_ok, 10, 1000, false)

        lag_adp = AdaptiveLagging(10, 1.5, 40, 2.0)
        @test !_should_rebuild_preconditioner(
            lag_adp, 3, 1, 0.7, 0.5, r_ok, 10, 1000, false)
        @test _should_rebuild_preconditioner(
            lag_adp, 3, 1, 0.7, 0.5, r_deg, 10, 1000, false)
        @test _should_rebuild_preconditioner(
            lag_adp, 11, 1, 0.7, 0.5, r_ok, 10, 1000, false)
        @test _should_rebuild_preconditioner(lag_adp, 3, 1, 1.1, 0.5, r_ok, 10, 1000, false)
        @test _should_rebuild_preconditioner(
            lag_adp, 3, 1, 0.6, 0.5, r_bad, 10, 1000, false)

        cfg_path = joinpath(
            @__DIR__, "..", "..", "examples", "bump_channel_flow", "bump_channel_flow_config.yml"
        )
        base_cfg = load_config(cfg_path)
        mktempdir() do tmp
            out_cfg = OutputConfig(
                tmp,
                "test_case",
                false,
                joinpath(tmp, "solver.log"),
                joinpath(tmp, "solver_history.csv"),
                1,
                2,
                true
            )
            test_cfg = SimulationConfig(
                base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver, out_cfg
            )
            logger = SolverLogger(test_cfg, MPI.COMM_NULL; print_stdout = false)
            Euler3DImplicit.log_header!(logger, 1, 100)
            eq0 = SVector(1.0, 0.5, 0.2, 0.1, 2.0)
            mem = query_memory_mib(MPI.COMM_NULL)
            @test mem.rss_max_mib > 0.0
            e0 = NonlinearHistoryEntry(
                0, 0.5, 1.0, 1.0, eq0, ones(SVector{5, Float64}),
                0.0, 0, 0, false, false, 0.01, 0.0,
                mem.rss_max_mib, mem.rss_total_mib, mem.heap_total_mib
            )
            e1 = NonlinearHistoryEntry(
                1, 0.5, 0.1, 0.1, 0.1 .* eq0, 0.1 .* ones(SVector{5, Float64}),
                1.0, 5, 6, true, false, 0.05, 0.04,
                mem.rss_max_mib, mem.rss_total_mib, mem.heap_total_mib
            )
            e2 = NonlinearHistoryEntry(
                2, 5.0, 1.0e-11, 1.0e-11, 1.0e-11 .* eq0,
                1.0e-11 .* ones(SVector{5, Float64}), 1.0, 8, 9, true, true, 0.09, 0.04,
                mem.rss_max_mib, mem.rss_total_mib, mem.heap_total_mib
            )
            Euler3DImplicit.log_step!(logger, e0)
            Euler3DImplicit.log_step!(logger, e1)
            Euler3DImplicit.log_step!(logger, e2)
            Euler3DImplicit.log_info!(logger, "Stage info test message")
            Euler3DImplicit.log_warn!(logger, "Stage warn test message")
            res = NonlinearSolveResult(
                true, 2, 5.0, 1.0, eq0, 1.0e-11, 1.0e-11,
                1.0e-11 .* eq0, 13, 15, 2, 0.09, mem.rss_max_mib, mem.rss_total_mib, [
                    e0, e1, e2]
            )
            Euler3DImplicit.finalize_logger!(logger, res)
            close_logger!(logger)

            @test isfile(out_cfg.log_file)
            @test isfile(out_cfg.history_file)
            @test isfile(joinpath(tmp, "solver_meta.yml"))
            log_txt = read(out_cfg.log_file, String)
            # header_interval = 2 repeats streamlined table header with Step(s)
            @test count("Step(s)", log_txt) >= 2
            @test !occursin("Rel_momX", log_txt)
            @test occursin("[Info] Stage info test message", log_txt)
            @test occursin("[Warn] Stage warn test message", log_txt)
            csv_lines = readlines(out_cfg.history_file)
            @test length(csv_lines) == 4
            @test occursin("step_time_s", csv_lines[1])
            @test occursin("rss_total_mib", csv_lines[1])
            meta_parsed = YAML.load_file(joinpath(tmp, "solver_meta.yml"))
            @test meta_parsed["status"] == "CONVERGED"
            braille = render_braille_residual_plot(res.history)
            @test occursin("Convergence Curve", braille)
            adj_braille = render_braille_adjoint_plot(
                "bump_drag", [0.0, 10.0, 20.0], [1.0, 1.0e-5, 1.0e-10]
            )
            @test occursin("Adjoint Convergence [bump_drag]:", adj_braille)
            @test !isfile(joinpath(tmp, "adjoint_solver.log"))

            logger_adj = SolverLogger(test_cfg, MPI.COMM_NULL; print_stdout = false)
            Euler3DImplicit.log_info!(logger_adj, "Primal-stage exclusive message")
            Euler3DImplicit.open_adjoint_log!(logger_adj)
            Euler3DImplicit.log_adjoint_banner!(logger_adj, 1)
            Euler3DImplicit.log_adjoint_header!(logger_adj, "bump_drag", 1, 1)
            Euler3DImplicit.log_adjoint_iter!(
                logger_adj, 20, 1.180698e+01, 8.110336e-01, 4.52)
            Euler3DImplicit.log_adjoint_footer!(logger_adj)
            Euler3DImplicit.log_adjoint_plot!(
                logger_adj, "bump_drag", [0.0, 10.0, 20.0], [1.0, 1.0e-5, 1.0e-10]
            )
            Euler3DImplicit.close_adjoint_log!(logger_adj)
            Euler3DImplicit.log_info!(logger_adj, "Post-adjoint summary pointer")
            close_logger!(logger_adj)

            solver_only_txt = read(joinpath(tmp, "solver.log"), String)
            adj_only_txt = read(joinpath(tmp, "adjoint_solver.log"), String)
            adj_only_lines = split(adj_only_txt, '\n')
            @test length(Euler3DImplicit._ADJ_TABLE_SEP) ==
                  length(Euler3DImplicit._ADJ_TABLE_HEADER)
            @test occursin("Euler3DImplicit Discrete Adjoint", adj_only_lines[1])
            @test findall(" | ", adj_only_lines[4]) == findall(" | ", adj_only_lines[6])
            @test occursin("Adjoint Convergence [bump_drag]:", adj_only_txt)
            @test occursin("Primal-stage exclusive message", solver_only_txt)
            @test occursin("Post-adjoint summary pointer", solver_only_txt)
            @test !occursin("Adjoint Convergence [bump_drag]:", solver_only_txt)
            @test !occursin("Primal-stage exclusive message", adj_only_txt)
        end

        mktempdir() do tmp_div
            out_div = OutputConfig(
                tmp_div,
                "div_case",
                false,
                joinpath(tmp_div, "solver.log"),
                joinpath(tmp_div, "solver_history.csv"),
                1,
                50,
                false
            )
            cfg_div = SimulationConfig(
                base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver, out_div
            )
            logger_div = SolverLogger(cfg_div, MPI.COMM_NULL; print_stdout = false)
            Euler3DImplicit.log_header!(logger_div, 1, 100)
            eq0 = SVector(1.0, 0.5, 0.2, 0.1, 2.0)
            mem = query_memory_mib(MPI.COMM_NULL)
            ediv = NonlinearHistoryEntry(
                1, 0.5, 2.0e3, 2.0e3, 2.0e3 .* eq0, 2.0e3 .* ones(SVector{5, Float64}),
                1.0, 3, 3, true, false, 0.02, 0.02,
                mem.rss_max_mib, mem.rss_total_mib, mem.heap_total_mib
            )
            Euler3DImplicit.log_step!(logger_div, ediv)
            res_div = NonlinearSolveResult(
                false, 1, 0.5, 1.0, eq0, 2.0e3, 2.0e3, 2.0e3 .* eq0,
                3, 3, 1, 0.02, mem.rss_max_mib, mem.rss_total_mib, [ediv],
                :diverged, "Relative residual exceeded divergence threshold"
            )
            Euler3DImplicit.finalize_logger!(logger_div, res_div)
            close_logger!(logger_div)
            log_div_txt = read(out_div.log_file, String)
            @test occursin("Failed (DIVERGED)", log_div_txt)
            @test occursin("[Warn] Solver DIVERGED", log_div_txt)
            meta_div = YAML.load_file(joinpath(tmp_div, "solver_meta.yml"))
            @test meta_div["status"] == "DIVERGED"
        end
    end

    @testset "Line Search & End-to-End Serial bump_channel_flow" begin
        cfg_path = joinpath(
            @__DIR__, "..", "..", "examples", "bump_channel_flow", "bump_channel_flow_config.yml"
        )
        cfg = load_config(cfg_path)
        mktempdir() do tmp
            sim = solve(cfg, MPI.COMM_NULL; print_stdout = false, output_dir = tmp)
            res = sim.result
            @test res.converged
            @test res.final_rel_R <= 1.0e-10
            @test res.peak_rss_total_mib > 0.0
            @test length(res.history) == res.n_iters + 1
            @test length(sim.vtk_files) == 1
            @test isfile(sim.vtk_files[1]) && filesize(sim.vtk_files[1]) > 0
            @test isfile(joinpath(tmp, "solver.log"))
            @test isfile(joinpath(tmp, "solver_history.csv"))
            @test isfile(joinpath(tmp, "solver_meta.yml"))

            bi = compute_boundary_integrals(sim.U, sim.disc)
            mdot_in = bi["inlet"].mass_flow
            mdot_out = bi["outlet"].mass_flow
            @test abs(mdot_in + mdot_out) / abs(mdot_in) < 1.0e-10
            @test bi["inlet"].mean_p0 ≈ 101325.0 rtol = 1.0e-3
            @test bi["inlet"].mean_T0 ≈ 300.0 rtol = 1.0e-3
            @test bi["outlet"].mean_p ≈ 80000.0 rtol = 1.0e-3
            @test bi["wall"].mass_flow == 0.0

            U_try = similar(sim.U)
            R_try = zeros(Float64, 5, sim.disc.n_owned)
            ΔU_bad = zeros(Float64, 5, sim.disc.n_owned)
            ΔU_bad[1, 1] = -10.0 * sim.U[1, 1]
            ws = ResidualWorkspace(sim.dmesh)
            ls_bad = BacktrackingLineSearchConfig(1.0, 0.4, 0.5, 3)
            ls_out = line_search!(
                U_try, R_try, sim.U, ΔU_bad, sim.disc, ws,
                res.final_norm_R, res.final_norm_R, 1.0, ls_bad
            )
            @test !ls_out.accepted

            U_init = Matrix{Float64}(undef, 5, sim.dmesh.n_local)
            initialize_flow!(U_init, cfg, sim.disc)
            div_out = solve_steady!(
                U_init, sim.disc, ws, cfg, MPI.COMM_NULL;
                divergence_ratio = 0.01
            )
            @test !div_out.converged && div_out.status == :diverged && div_out.n_iters == 1
        end
    end
end

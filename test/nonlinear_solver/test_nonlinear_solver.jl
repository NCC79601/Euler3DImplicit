using Test
using Euler3DImplicit: MPI, SVector, YAML, _compute_positivity_step_limit,
                       _compute_ptc_and_steady_norms, _polynomial_backtrack_step,
                       _should_rebuild_preconditioner, check_state_positivity,
                       compute_eq_ref_scales, compute_residual_norms,
                       initial_cfl, line_search!, query_memory_mib,
                       render_braille_adjoint_plot, render_braille_residual_plot,
                       shrink_cfl, update_cfl

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) ||
    include(joinpath(@__DIR__, "..", "test_resources.jl"))

@testset "Nonlinear Solver: PTC, Globalization, Logger & Steady Solve" begin
    @testset "Switched Evolution Relaxation (SER) & Step-Size CFL Coupling" begin
        ptc = SwitchedEvolutionRelaxationConfig(;
            cfl_init = 0.5, cfl_min = 0.1, cfl_max = 1.0e6,
            β = 1.0, shrink_on_failure = 0.5, max_growth_factor = 10.0
        )
        @test initial_cfl(ptc) ≈ 0.5
        @test update_cfl(ptc, 1.0, 0.5, 1.0; α = 1.0, α_init = 1.0) ≈ 2.0
        @test update_cfl(ptc, 2.0, 1.0e-5, 1.0; α = 1.0, α_init = 1.0) ≈ 20.0
        @test update_cfl(ptc, 5.0e5, 0.1, 1.0; α = 1.0, α_init = 1.0) ≈ 1.0e6
        @test update_cfl(ptc, 0.2, 2.0, 1.0; α = 1.0, α_init = 1.0) ≈ 0.1
        # Step-size coupling: mild backtracking (0.25 <= α < 1.0) holds CFL; strong backtracking (α < 0.25) shrinks CFL
        @test update_cfl(ptc, 10.0, 0.5, 1.0; α = 0.5, α_init = 1.0) ≈ 10.0
        @test update_cfl(ptc, 10.0, 0.5, 1.0; α = 0.25, α_init = 1.0) ≈ 10.0
        @test update_cfl(ptc, 10.0, 0.5, 1.0; α = 0.2, α_init = 1.0) ≈ 5.0
        @test shrink_cfl(ptc, 1.0) ≈ 0.5
        @test shrink_cfl(ptc, 0.15) ≈ 0.1

        # Constrained-PTC min_growth_factor on accepted full steps (α == α_init)
        ptc_ramp = SwitchedEvolutionRelaxationConfig(;
            cfl_init = 0.5, cfl_min = 0.1, cfl_max = 1.0e6,
            β = 1.0, shrink_on_failure = 0.5, max_growth_factor = 10.0,
            min_growth_factor = 1.4
        )
        @test update_cfl(ptc_ramp, 10.0, 1.0, 1.0; α = 1.0, α_init = 1.0) ≈ 14.0
        @test update_cfl(ptc_ramp, 10.0, 0.5, 1.0; α = 1.0, α_init = 1.0) ≈ 20.0
        @test update_cfl(ptc_ramp, 10.0, 0.5, 1.0; α = 0.4, α_init = 1.0) ≈ 10.0
        @test update_cfl(ptc_ramp, 10.0, 0.5, 1.0; α = 0.2, α_init = 1.0) ≈ 5.0
    end

    @testset "Polynomial Backtracking, Analytical Positivity Limit, Norms & State Checks" begin
        # 1st backtrack: 2-point quadratic with ϕ(0) = ϕ0, ϕ'(0) = -2 ϕ0
        ϕ0 = 2.0
        dϕ0 = -2.0 * ϕ0
        ϕ_quad(α) = ϕ0 * (1.0 - 2.0 * α + 4.0 * α^2) # exact minimizer at α* = 0.25
        α_q = _polynomial_backtrack_step(1.0, ϕ_quad(1.0), ϕ0, dϕ0, 0.1, 0.5)
        @test α_q !== nothing && α_q ≈ 0.25

        # Safeguard clamping to [σ_min * α, σ_max * α]
        ϕ_steep(α) = ϕ0 * (1.0 - 2.0 * α + 50.0 * α^2) # exact min 0.02 < 0.1
        @test _polynomial_backtrack_step(1.0, ϕ_steep(1.0), ϕ0, dϕ0, 0.1, 0.5) ≈ 0.1
        ϕ_flat(α) = ϕ0 * (1.0 - 2.0 * α + 1.2 * α^2) # exact min 5/6 > 0.5
        @test _polynomial_backtrack_step(1.0, ϕ_flat(1.0), ϕ0, dϕ0, 0.1, 0.5) ≈ 0.5

        # Subsequent backtrack: 3-point cubic (a > 0)
        ϕ_c1(α) = 1.0 - 2.0 * α + 3.0 * α^2 + 2.0 * α^3
        α_c1_exact = (-3.0 + sqrt(21.0)) / 6.0 # ≈ 0.26376 ∈ [0.06, 0.30]
        α_c1 = _polynomial_backtrack_step(
            0.6, ϕ_c1(0.6), 1.0, -2.0, 0.1, 0.5; α_prev = 1.0, ϕ_prev = ϕ_c1(1.0)
        )
        @test α_c1 !== nothing && α_c1 ≈ α_c1_exact

        # Subsequent backtrack: 3-point cubic (a < 0, b > 0)
        ϕ_c2(α) = 1.0 - 2.0 * α + 5.0 * α^2 - 2.0 * α^3
        α_c2_exact = (5.0 - sqrt(13.0)) / 6.0 # ≈ 0.23241 ∈ [0.06, 0.30]
        α_c2 = _polynomial_backtrack_step(
            0.6, ϕ_c2(0.6), 1.0, -2.0, 0.1, 0.5; α_prev = 1.0, ϕ_prev = ϕ_c2(1.0)
        )
        @test α_c2 !== nothing && α_c2 ≈ α_c2_exact

        # Cubic with negative discriminant falls back cleanly to 2-point quadratic
        ϕ_neg_disc_prev = 1.0 - 2.0 * 1.0 + 1.0 - 3.0 # a < 0, D < 0
        ϕ_neg_disc_curr = 1.0 - 2.0 * 0.5 + 1.5
        α_fb = _polynomial_backtrack_step(
            0.5, ϕ_neg_disc_curr, 1.0, -2.0, 0.1, 0.5;
            α_prev = 1.0, ϕ_prev = ϕ_neg_disc_prev
        )
        @test α_fb !== nothing && 0.05 <= α_fb <= 0.25

        # Non-finite input returns nothing
        @test _polynomial_backtrack_step(0.5, Inf, 1.0, -2.0, 0.1, 0.5) === nothing
        @test _polynomial_backtrack_step(0.5, NaN, 1.0, -2.0, 0.1, 0.5) === nothing

        # BacktrackingLineSearchConfig fields (removed mu_rise, cfl_ref, nonmonotone_window)
        ls_cfg = BacktrackingLineSearchConfig(;
            α_init = 1.0, α_min = 1.0e-4, shrink = 0.5, max_steps = 10
        )
        @test ls_cfg.c1 == 1.0e-4 && ls_cfg.max_rel_change == 0.5
        @test !hasfield(BacktrackingLineSearchConfig, :μ_rise)
        @test !hasfield(BacktrackingLineSearchConfig, :cfl_ref)
        @test !hasfield(BacktrackingLineSearchConfig, :nonmonotone_window)

        # Analytical positivity step limit covering all branches of Q(α) = A α² + B α + C
        gas = GasProperties(1.4, 1.0)
        U_base = reshape(
            Vector(primitive_to_conservative(SVector(1.0, 0.0, 0.0, 0.0, 1.0), gas)), 5, 1
        )
        δ = 0.5

        # Case 1: A < 0, B < 0 (large momentum kick + negative energy)
        ΔU_aneg_bneg = reshape(Float64[0.0, 4.0, 0.0, 0.0, -2.0], 5, 1)
        α1 = _compute_positivity_step_limit(U_base, ΔU_aneg_bneg, 1, gas, δ, 1.0)
        @test 0.0 < α1 < 1.0
        α1_root = α1 / 0.99
        @test pressure(SVector{5}(U_base[:, 1] .+ α1_root .* ΔU_aneg_bneg[:, 1]), gas) ≈
              (1.0 - δ) * 1.0 atol = 1.0e-12
        @test pressure(SVector{5}(U_base[:, 1] .+ α1 .* ΔU_aneg_bneg[:, 1]), gas) >
              (1.0 - δ) * 1.0

        # Case 2: A < 0, B > 0 (positive energy + huge momentum kick)
        ΔU_aneg_bpos = reshape(Float64[0.0, 10.0, 0.0, 0.0, 2.0], 5, 1)
        α2 = _compute_positivity_step_limit(U_base, ΔU_aneg_bpos, 1, gas, δ, 1.0)
        @test 0.0 < α2 < 1.0
        α2_root = α2 / 0.99
        @test pressure(SVector{5}(U_base[:, 1] .+ α2_root .* ΔU_aneg_bpos[:, 1]), gas) ≈
              (1.0 - δ) * 1.0 atol = 1.0e-12

        # Case 3: A == 0 (pure linear internal energy drop)
        ΔU_azero = reshape(Float64[0.0, 0.0, 0.0, 0.0, -2.5], 5, 1)
        α3 = _compute_positivity_step_limit(U_base, ΔU_azero, 1, gas, δ, 1.0)
        @test α3 ≈ 0.99 * 0.5 atol = 1.0e-12

        # Case 4: Convex A > 0 dip (B < 0, B² - 4AC > 0)
        U_fast = reshape(
            Vector(primitive_to_conservative(SVector(1.0, 4.0, 0.0, 0.0, 1.0), gas)), 5, 1
        )
        ΔU_convex = reshape(Float64[-0.1, 0.0, 0.0, 0.0, -5.0], 5, 1)
        α4 = _compute_positivity_step_limit(U_fast, ΔU_convex, 1, gas, δ, 1.0)
        @test 0.0 < α4 < 1.0
        α4_root = α4 / 0.99
        @test pressure(SVector{5}(U_fast[:, 1] .+ α4_root .* ΔU_convex[:, 1]), gas) ≈
              (1.0 - δ) * 1.0 atol = 1.0e-12

        # Case 5: Density-limited (Δρ < 0 tighter than pressure)
        ΔU_rho = reshape(Float64[-2.0, 0.0, 0.0, 0.0, 10.0], 5, 1)
        α5 = _compute_positivity_step_limit(U_base, ΔU_rho, 1, gas, δ, 1.0)
        @test α5 ≈ 0.99 * 0.25 atol = 1.0e-12

        # Case 6: Non-finite ΔU returns 0.0
        ΔU_nan = reshape(Float64[0.0, NaN, 0.0, 0.0, 0.0], 5, 1)
        ΔU_inf = reshape(Float64[0.0, 0.0, 0.0, 0.0, Inf], 5, 1)
        @test _compute_positivity_step_limit(U_base, ΔU_nan, 1, gas, δ, 1.0) == 0.0
        @test _compute_positivity_step_limit(U_base, ΔU_inf, 1, gas, δ, 1.0) == 0.0

        # Case 7: α_bound > α_init returns α_init untouched (no 0.99 scaling)
        ΔU_mild = reshape(Float64[-0.01, 0.0, 0.0, 0.0, -0.01], 5, 1)
        @test _compute_positivity_step_limit(U_base, ΔU_mild, 1, gas, δ, 1.0) == 1.0
        @test (@allocated _compute_positivity_step_limit(
            U_base, ΔU_convex, 1, gas, δ, 1.0)) ==
              0

        R_mat = Float64[1.0 2.0; 0.0 3.0; 4.0 0.0; 0.0 0.0; 3.0 4.0]
        norm_g, eq = compute_residual_norms(R_mat, 2, MPI.COMM_NULL)
        @test eq[1] ≈ sqrt(5.0) && eq[2] ≈ 3.0 && eq[3] ≈ 4.0 && eq[4] == 0.0 && eq[5] ≈ 5.0
        @test norm_g ≈ sqrt(55.0)

        # Combined PTC + steady norm helper matches exact algebraic values with zero allocs
        ΔU_ptc = ones(Float64, 5, 2)
        Δτ_ptc = Float64[0.5, 2.0]
        vols_ptc = Float64[1.0, 2.0]
        nG, nR, eq_ptc = _compute_ptc_and_steady_norms(
            R_mat, ΔU_ptc, Δτ_ptc, vols_ptc, 0.5, 2, MPI.COMM_NULL
        )
        @test nR ≈ norm_g && eq_ptc ≈ eq
        G_exact = R_mat .+ hcat(fill(1.0, 5), fill(0.5, 5))
        @test nG ≈ Euler3DImplicit.norm(vec(G_exact))
        @test (@allocated _compute_ptc_and_steady_norms(
            R_mat, ΔU_ptc, Δτ_ptc, vols_ptc, 0.5, 2, MPI.COMM_NULL)) == 0

        # Unified momentum scale avoids x/y artificial 1e+11 jump from 1e-17 zeros
        eq0_zero_xy = SVector(5.0e-4, 6.0e-17, 6.0e-17, 6.5e-4, 1.8e-3)
        sc = compute_eq_ref_scales(eq0_zero_xy, Euler3DImplicit.norm(eq0_zero_xy))
        @test sc[2] ≈ sc[3] && sc[3] ≈ sc[4]
        @test sc[2] ≈ 6.5e-4 atol = 1.0e-10

        U_ok = hcat(
            Vector(primitive_to_conservative(SVector(1.0, 0.2, 0.0, 0.0, 1.0), gas)),
            Vector(primitive_to_conservative(SVector(0.8, 0.0, 0.1, 0.0, 0.7), gas))
        )
        @test check_state_positivity(U_ok, 2, gas, MPI.COMM_NULL)

        U_drop = copy(U_ok)
        U_drop[1, 1] = 0.4 * U_ok[1, 1]
        U_drop[5, 1] = 0.4 * U_ok[5, 1]
        @test check_state_positivity(U_drop, 2, gas, MPI.COMM_NULL)
    end

    @testset "Preconditioner Lagging Policy & Logger Telemetry" begin
        r_ok = LinearSolveResult(true, 10, 1.0e-5, 1.0e-5, 10)
        r_deg = LinearSolveResult(true, 45, 1.0e-5, 1.0e-5, 45)
        r_bad = LinearSolveResult(false, 100, 1.0e-1, 1.0e-1, 100)

        lag_fix = FixedIntervalLagging(5)
        @test _should_rebuild_preconditioner(lag_fix, 1, 0, 0.5, 0.5, r_ok, 10, false)
        @test !_should_rebuild_preconditioner(lag_fix, 3, 1, 0.7, 0.5, r_ok, 10, false)
        @test !_should_rebuild_preconditioner(lag_fix, 3, 1, 2.0, 0.5, r_deg, 10, false)
        @test _should_rebuild_preconditioner(lag_fix, 6, 1, 0.7, 0.5, r_ok, 10, false)
        @test _should_rebuild_preconditioner(lag_fix, 3, 1, 0.7, 0.5, r_bad, 10, false)
        @test _should_rebuild_preconditioner(lag_fix, 3, 1, 0.7, 0.5, r_ok, 10, true)
        @test _should_rebuild_preconditioner(NoLagging(), 3, 1, 0.6, 0.5, r_ok, 10, false)

        lag_adp = AdaptiveLagging(10, 1.5, 40, 2.0)
        @test !_should_rebuild_preconditioner(lag_adp, 3, 1, 0.7, 0.5, r_ok, 10, false)
        @test _should_rebuild_preconditioner(lag_adp, 3, 1, 0.7, 0.5, r_deg, 10, false)
        @test _should_rebuild_preconditioner(lag_adp, 11, 1, 0.7, 0.5, r_ok, 10, false)
        @test _should_rebuild_preconditioner(lag_adp, 3, 1, 1.1, 0.5, r_ok, 10, false)
        @test _should_rebuild_preconditioner(lag_adp, 3, 1, 0.6, 0.5, r_bad, 10, false)

        base_cfg = load_config(BUMP_FLOW_CONFIG)
        mktempdir() do tmp
            out_cfg = OutputConfig(;
                directory = tmp,
                vtk_prefix = "test_case",
                write_vtk = false,
                log_file = joinpath(tmp, "solver.log"),
                history_file = joinpath(tmp, "solver_history.csv"),
                monitor_file = joinpath(tmp, "monitor_history.csv"),
                print_interval = 1,
                header_interval = 2,
                terminal_plot = true
            )
            test_cfg = SimulationConfig(
                base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver, out_cfg
            )
            logger = SolverLogger(test_cfg, MPI.COMM_NULL; print_stdout = false)
            Euler3DImplicit.log_header!(logger, 1, 100)
            eq0 = SVector(1.0, 0.5, 0.2, 0.1, 2.0)
            mem = query_memory_mib(MPI.COMM_NULL)
            @test mem.rss_max_mib > 0.0
            e0 = NonlinearHistoryEntry(;
                iter = 0, cfl = 0.5, norm_R = 1.0, rel_R = 1.0,
                eq_norms = eq0, eq_rel = ones(SVector{5, Float64}),
                α = 0.0, gmres_iters = 0, jvp_evals = 0,
                pc_rebuilt = false, limiter_frozen = false,
                wall_time_s = 0.01, step_time_s = 0.0,
                rss_max_mib = mem.rss_max_mib, rss_total_mib = mem.rss_total_mib,
                heap_total_mib = mem.heap_total_mib
            )
            e1 = NonlinearHistoryEntry(;
                iter = 1, cfl = 0.5, norm_R = 0.1, rel_R = 0.1,
                eq_norms = 0.1 .* eq0, eq_rel = 0.1 .* ones(SVector{5, Float64}),
                α = 1.0, gmres_iters = 5, jvp_evals = 6,
                pc_rebuilt = true, limiter_frozen = false,
                wall_time_s = 0.05, step_time_s = 0.04,
                rss_max_mib = mem.rss_max_mib, rss_total_mib = mem.rss_total_mib,
                heap_total_mib = mem.heap_total_mib
            )
            e2 = NonlinearHistoryEntry(;
                iter = 2, cfl = 5.0, norm_R = 1.0e-11, rel_R = 1.0e-11,
                eq_norms = 1.0e-11 .* eq0, eq_rel = 1.0e-11 .* ones(SVector{5, Float64}),
                α = 1.0, gmres_iters = 8, jvp_evals = 9,
                pc_rebuilt = true, limiter_frozen = true,
                wall_time_s = 0.09, step_time_s = 0.04,
                rss_max_mib = mem.rss_max_mib, rss_total_mib = mem.rss_total_mib,
                heap_total_mib = mem.heap_total_mib
            )
            Euler3DImplicit.log_step!(logger, e0)
            Euler3DImplicit.log_step!(logger, e1)
            Euler3DImplicit.log_step!(logger, e2)
            Euler3DImplicit.log_info!(logger, "Stage info test message")
            Euler3DImplicit.log_warn!(logger, "Stage warn test message")
            res = NonlinearSolveResult(;
                converged = true, n_iters = 2, final_cfl = 5.0,
                norm_R0 = 1.0, eq_ref_scales = eq0,
                final_norm_R = 1.0e-11, final_rel_R = 1.0e-11,
                final_eq_norms = 1.0e-11 .* eq0,
                total_gmres_iters = 13, total_jvp_evals = 15,
                total_pc_rebuilds = 2, wall_time_s = 0.09,
                peak_rss_max_mib = mem.rss_max_mib, peak_rss_total_mib = mem.rss_total_mib,
                history = [e0, e1, e2]
            )
            @test occursin("NonlinearSolveResult(", sprint(show, res))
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
            out_div = OutputConfig(;
                directory = tmp_div,
                vtk_prefix = "div_case",
                write_vtk = false,
                log_file = joinpath(tmp_div, "solver.log"),
                history_file = joinpath(tmp_div, "solver_history.csv"),
                monitor_file = joinpath(tmp_div, "monitor_history.csv"),
                print_interval = 1,
                header_interval = 50,
                terminal_plot = false
            )
            cfg_div = SimulationConfig(
                base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver, out_div
            )
            logger_div = SolverLogger(cfg_div, MPI.COMM_NULL; print_stdout = false)
            Euler3DImplicit.log_header!(logger_div, 1, 100)
            eq0 = SVector(1.0, 0.5, 0.2, 0.1, 2.0)
            mem = query_memory_mib(MPI.COMM_NULL)
            ediv = NonlinearHistoryEntry(;
                iter = 1, cfl = 0.5, norm_R = 2.0e3, rel_R = 2.0e3,
                eq_norms = 2.0e3 .* eq0, eq_rel = 2.0e3 .* ones(SVector{5, Float64}),
                α = 1.0, gmres_iters = 3, jvp_evals = 3,
                pc_rebuilt = true, limiter_frozen = false,
                wall_time_s = 0.02, step_time_s = 0.02,
                rss_max_mib = mem.rss_max_mib, rss_total_mib = mem.rss_total_mib,
                heap_total_mib = mem.heap_total_mib
            )
            Euler3DImplicit.log_step!(logger_div, ediv)
            res_div = NonlinearSolveResult(;
                converged = false, n_iters = 1, final_cfl = 0.5,
                norm_R0 = 1.0, eq_ref_scales = eq0,
                final_norm_R = 2.0e3, final_rel_R = 2.0e3,
                final_eq_norms = 2.0e3 .* eq0,
                total_gmres_iters = 3, total_jvp_evals = 3,
                total_pc_rebuilds = 1, wall_time_s = 0.02,
                peak_rss_max_mib = mem.rss_max_mib, peak_rss_total_mib = mem.rss_total_mib,
                history = [ediv],
                status = :diverged,
                termination_reason = "Relative residual exceeded divergence threshold"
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
        cfg = load_config(BUMP_FLOW_CONFIG)
        mktempdir() do tmp
            sim = solve(cfg, MPI.COMM_NULL; print_stdout = false, output_dir = tmp)
            res = sim.result
            @test res.converged
            @test !res.limiter_frozen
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
            Δτ_bad = fill(1.0, sim.disc.n_owned)
            ws = ResidualWorkspace(sim.dmesh)
            ls_bad = BacktrackingLineSearchConfig(;
                α_init = 1.0, α_min = 0.4, shrink = 0.5, max_steps = 3
            )
            ls_out = line_search!(
                U_try, R_try, sim.U, ΔU_bad, Δτ_bad, sim.disc, ws,
                res.final_norm_R, ls_bad
            )
            @test !ls_out.accepted && ls_out.n_evals == 0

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

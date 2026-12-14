using Test
using Euler3DImplicit
using Euler3DImplicit: AdjointLinearOperator, BlockILU0Preconditioner,
                       Enzyme, GeometryDiffTopology, JFNKLinearOperator, MPI,
                       _build_adjoint_diff_workspace,
                       _evaluate_active_residual_and_objective!,
                       _evaluate_objective_root, _zero_active_buffers!,
                       assemble_jacobian_1st!, build_block_csr_pattern, compute_jvp!,
                       compute_residual_2nd!, compute_vjp!, dot, extract_bc_params,
                       factorize!, latest_monitor_values, norm, parse_monitors,
                       recompute_geometry_and_wlsq!, solve_linear_system!,
                       transpose_block_csr, YAML

function _make_adjoint_test_config(
        out_dir::AbstractString;
        p_out::Float64 = 80.0e3,
        pressure_mode::String = "uniform",
        ptc_cfl::Float64 = Inf,
        adj_solver::String = "GMRES",
        adj_ptc::Union{Nothing, AbstractPTCConfig} = nothing,
        steady_tol::Float64 = 1.0e-10,
        export_vtk::Bool = true,
        include_ks::Bool = true,
        terminal_plot::Bool = false,
        first_order_startup::Bool = true,
        cfl_init::Union{Nothing, Float64} = nothing,
        limiter_freezing::Union{Nothing, LimiterFreezingConfig} = nothing
)::SimulationConfig
    base_cfg = load_config(
        joinpath(
        @__DIR__,
        "..",
        "..",
        "examples",
        "bump_channel_flow",
        "bump_channel_flow_config.yml"
    )
    )
    bcs = AbstractBoundaryCondition[bc isa OutletBC ?
                                    OutletBC(
                                        bc.name,
                                        bc.patch_names,
                                        p_out,
                                        bc.backflow_temperature,
                                        pressure_mode
                                    ) : bc
                                    for bc in base_cfg.physics.boundary_conditions]
    phys = PhysicsConfig(
        base_cfg.physics.equation,
        base_cfg.physics.fluid,
        base_cfg.physics.reference_state,
        base_cfg.physics.accuracy_order,
        base_cfg.physics.gradient,
        base_cfg.physics.flux,
        base_cfg.physics.limiter,
        bcs,
        base_cfg.physics.initial_conditions
    )

    nl = base_cfg.solver.nonlinear_solver
    ptc_use = cfl_init === nothing ? nl.ptc :
              SwitchedEvolutionRelaxationConfig(
        cfl_init, nl.ptc.cfl_min, nl.ptc.cfl_max, nl.ptc.β,
        nl.ptc.shrink_on_failure, nl.ptc.max_growth_factor
    )
    startup_use = FirstOrderStartupConfig(
        first_order_startup && nl.first_order_startup.enabled,
        nl.first_order_startup.max_iterations,
        nl.first_order_startup.residual_threshold,
        nl.first_order_startup.cfl_max,
        nl.first_order_startup.cfl_after_switch
    )
    nl_new = NonlinearSolverConfig(
        ptc_use,
        nl.line_search,
        nl.preconditioner_lagging,
        limiter_freezing === nothing ? nl.limiter_freezing : limiter_freezing,
        startup_use,
        ConstRelativeResidualDrop(steady_tol),
        nl.max_iterations
    )
    adj_cfg = if adj_ptc !== nothing || adj_solver != "GMRES"
        AdjointSolverConfig(
            adj_solver,
            100,
            500,
            1.0e-10,
            export_vtk,
            "",
            "adjoint_derivatives",
            adj_ptc,
            50,
            1.0e-2
        )
    else
        AdjointSolverConfig(
            100,
            500,
            1.0e-10,
            export_vtk,
            "",
            "adjoint_derivatives",
            ptc_cfl
        )
    end
    solver_new = SolverConfig(
        base_cfg.solver.parallel,
        base_cfg.solver.linear_solver,
        nl_new,
        adj_cfg
    )
    out_new = OutputConfig(
        String(out_dir),
        "bump_adjoint",
        false,
        joinpath(String(out_dir), "solver.log"),
        joinpath(String(out_dir), "solver_history.csv"),
        joinpath(String(out_dir), "monitor_history.csv"),
        base_cfg.output.print_interval,
        base_cfg.output.monitor_interval,
        base_cfg.output.header_interval,
        terminal_plot
    )

    mon_dicts = Any[
        Dict(
            "name" => "inlet_p0",
            "type" => "mass_flow_average",
            "field" => "total_pressure",
            "patch_name" => ["FlowDomain.Inlet"],
            "output" => false
        ),
        Dict(
            "name" => "outlet_p0",
            "type" => "mass_flow_average",
            "field" => "total_pressure",
            "patch_name" => ["FlowDomain.Outlet"],
            "output" => false
        ),
        Dict(
            "name" => "total_pressure_ratio",
            "type" => "ratio",
            "numerator" => "outlet_p0",
            "denominator" => "inlet_p0",
            "adjoint" => true
        ),
        Dict(
            "name" => "bump_drag",
            "type" => "force",
            "patch_name" => ["FlowDomain.Wall_bump"],
            "direction" => [0.0, 0.0, 1.0],
            "adjoint" => true
        )
    ]
    if include_ks
        push!(
            mon_dicts,
            Dict(
                "name" => "max_mach_ks",
                "type" => "volume_ks_max",
                "field" => "mach",
                "ks_rho" => 50.0,
                "adjoint" => true
            )
        )
    end
    mons = parse_monitors(mon_dicts)

    return SimulationConfig(
        base_cfg.metadata,
        base_cfg.mesh,
        phys,
        solver_new,
        out_new,
        mons
    )
end

@testset "Discrete Adjoint: Geometry, Transpose, VJP, Forward-AD & FD" begin
    mktempdir() do tmpdir
        cfg_main = _make_adjoint_test_config(
            joinpath(tmpdir, "main"); steady_tol = 1.0e-12, terminal_plot = true
        )
        sim = solve(cfg_main, MPI.COMM_NULL; print_stdout = false)
        dmesh = sim.dmesh
        disc = sim.disc
        U = sim.U
        ws = ResidualWorkspace(dmesh)
        n_owned = disc.n_owned
        @test sim.result.converged
        @test length(sim.adjoint) == 3

        @testset "GeometryDiffTopology & recompute_geometry_and_wlsq! Exactness" begin
            diff_ws = _build_adjoint_diff_workspace(
                dmesh, disc, sim.monitors.resolved, length(sim.monitors.resolved), cfg_main
            )
            act = diff_ws.act
            recompute_geometry_and_wlsq!(
                act.geom_nd,
                act.bc_pdatas,
                act.mon_pdatas,
                act.wlsq_coeffs,
                copy(dmesh.raw_mesh.coords),
                diff_ws.ctx.diff_topo,
                disc.wlsq,
                cfg_main.physics.gradient,
                disc.ref,
                act.q_buf,
                act.w_buf
            )
            @test maximum(abs, act.geom_nd.coords .- disc.geom.coords) == 0.0
            @test maximum(abs, act.geom_nd.volumes .- disc.geom.volumes) < 1.0e-14
            @test maximum(abs, act.geom_nd.edge_normals .- disc.geom.edge_normals) <
                  1.0e-14
            @test maximum(abs, act.wlsq_coeffs .- disc.wlsq.coeffs) < 1.0e-14
            for (k, pair) in enumerate(disc.bcs)
                @test maximum(
                    abs, act.bc_pdatas[k].owned_normals .- pair[1].owned_normals
                ) < 1.0e-14
                @test maximum(abs, act.bc_pdatas[k].face_areas .- pair[1].face_areas) <
                      1.0e-14
            end
        end

        @testset "BlockCSR Exact Transpose & Matrix-Free VJP vs JVP Identity" begin
            M1 = build_block_csr_pattern(disc.topo, n_owned)
            Δτ = ones(Float64, n_owned)
            assemble_jacobian_1st!(M1, U, Δτ, disc, MPI.COMM_NULL; include_time_term = true)
            M1_T = transpose_block_csr(M1)

            n_vec = 5 * n_owned
            v = [sin(0.37 * k) + 0.25 * cos(0.19 * k) for k in 1:n_vec]
            z = [cos(0.41 * k) - 0.30 * sin(0.23 * k) for k in 1:n_vec]

            Mv = zeros(Float64, n_vec)
            MTz = zeros(Float64, n_vec)
            Euler3DImplicit.block_matvec!(Mv, M1, v)
            Euler3DImplicit.block_matvec!(MTz, M1_T, z)
            @test abs(dot(z, Mv) - dot(v, MTz)) / max(abs(dot(z, Mv)), 1.0e-30) < 1.0e-14

            op_jvp = JFNKLinearOperator(
                U, Δτ, disc, ws;
                prec = nothing, comm = MPI.COMM_NULL,
                order = 2, include_time_term = false,
                exchange_halo = true, freeze_limiter = false
            )
            op_vjp = AdjointLinearOperator(
                U, Δτ, disc, ws;
                prec = nothing, comm = MPI.COMM_NULL,
                order = 2, include_time_term = false,
                exchange_halo = true, freeze_limiter = false
            )
            Jv = similar(v)
            JTz = similar(z)
            compute_jvp!(Jv, op_jvp, v; apply_prec = false)
            compute_vjp!(JTz, op_vjp, z; apply_prec = false)
            @test abs(dot(z, Jv) - dot(v, JTz)) / max(abs(dot(z, Jv)), 1.0e-30) < 1.0e-13
        end

        @testset "End-to-End Adjoint vs Forward-AD, PTC & Output Artifacts" begin
            dX_dir = zeros(Float64, 3, dmesh.n_local)
            for i in 1:n_owned, d in 1:3

                dX_dir[d, i] = 1.0e-3 * sin(0.53 * i + 0.71 * d)
            end
            dα_bc_dir = [100.0, 1.0, -50.0]

            for adj_res in sim.adjoint
                @test adj_res.converged
                @test adj_res.rel_residual <= 1.0e-10
                fwd = verify_adjoint_forward_ad(
                    U, dmesh, disc, ws, sim.monitors, cfg_main,
                    adj_res.name, dX_dir, dα_bc_dir, MPI.COMM_NULL
                )
                @test fwd.linear_converged
                adj_dir = dot(adj_res.dJ_dX[:, 1:n_owned], dX_dir[:, 1:n_owned]) +
                          dot([s[2] for s in adj_res.bc_derivatives], dα_bc_dir)
                @test abs(adj_dir - fwd.dJ_total) / max(abs(fwd.dJ_total), 1.0e-30) < 1.0e-6
            end

            # S9-08: Adjoint-PTC (legacy shorthand + structured SER) and BiCGSTAB equivalence on converged U
            cfg_ptc = _make_adjoint_test_config(
                joinpath(tmpdir, "ptc"); ptc_cfl = 100.0, export_vtk = false
            )
            adj_ptc = solve_adjoints!(
                copy(U), dmesh, disc, ws, sim.monitors, cfg_ptc, MPI.COMM_NULL
            )
            for (a_inf, a_ptc) in zip(sim.adjoint, adj_ptc)
                @test a_ptc.converged
                @test norm(a_inf.ψ[:, 1:n_owned] .- a_ptc.ψ[:, 1:n_owned]) /
                      max(norm(a_inf.ψ[:, 1:n_owned]), 1.0e-30) < 1.0e-8
                @test norm(a_inf.dJ_dX[:, 1:n_owned] .- a_ptc.dJ_dX[:, 1:n_owned]) /
                      max(norm(a_inf.dJ_dX[:, 1:n_owned]), 1.0e-30) < 1.0e-8
            end

            cfg_bicg = _make_adjoint_test_config(
                joinpath(tmpdir, "bicg");
                adj_solver = "BiCGSTAB", export_vtk = false, include_ks = false
            )
            mon_bicg = MonitorManager(dmesh, disc, cfg_bicg, MPI.COMM_NULL)
            adj_bicg = solve_adjoints!(
                copy(U), dmesh, disc, ws, mon_bicg, cfg_bicg, MPI.COMM_NULL
            )
            for a_bicg in adj_bicg
                a_ref = only([r for r in sim.adjoint if r.name == a_bicg.name])
                @test a_bicg.converged
                @test norm(a_ref.ψ[:, 1:n_owned] .- a_bicg.ψ[:, 1:n_owned]) /
                      max(norm(a_ref.ψ[:, 1:n_owned]), 1.0e-30) < 1.0e-7
                @test norm(a_ref.dJ_dX[:, 1:n_owned] .- a_bicg.dJ_dX[:, 1:n_owned]) /
                      max(norm(a_ref.dJ_dX[:, 1:n_owned]), 1.0e-30) < 1.0e-7
            end

            # S9-07: Frozen-limiter primal-adjoint consistency (VJP identity & Forward-AD agreement)
            ws_frz = ResidualWorkspace(dmesh)
            R_tmp = zeros(Float64, 5, n_owned)
            compute_residual_2nd!(
                R_tmp, U, disc, ws_frz, MPI.COMM_NULL; freeze_limiter = false)
            Δτ_one = ones(Float64, n_owned)
            op_jvp_f = JFNKLinearOperator(
                U, Δτ_one, disc, ws_frz;
                prec = nothing, comm = MPI.COMM_NULL,
                order = 2, include_time_term = false,
                exchange_halo = true, freeze_limiter = true
            )
            op_vjp_f = AdjointLinearOperator(
                U, Δτ_one, disc, ws_frz;
                prec = nothing, comm = MPI.COMM_NULL,
                order = 2, include_time_term = false,
                exchange_halo = true, freeze_limiter = true
            )
            n_vec_f = 5 * n_owned
            vf = [sin(0.29 * k) for k in 1:n_vec_f]
            zf = [cos(0.37 * k) for k in 1:n_vec_f]
            Jvf = compute_jvp!(similar(vf), op_jvp_f, vf; apply_prec = false)
            JTzf = compute_vjp!(similar(zf), op_vjp_f, zf; apply_prec = false)
            @test abs(dot(zf, Jvf) - dot(vf, JTzf)) / max(abs(dot(zf, Jvf)), 1.0e-30) <
                  1.0e-13

            cfg_frz = _make_adjoint_test_config(
                joinpath(tmpdir, "frz");
                export_vtk = false, include_ks = false,
                limiter_freezing = LimiterFreezingConfig(true, 1.0e-2, 5)
            )
            sim_frz = solve(cfg_frz, MPI.COMM_NULL; print_stdout = false)
            @test sim_frz.result.converged
            @test sim_frz.result.limiter_frozen

            # Verify frozen-limiter adjoint total derivative against exact frozen Forward-AD
            ws_frz_chk = ResidualWorkspace(sim_frz.dmesh)
            # Re-solve primal with exposed ws so we have the exact frozen Ψ for Forward-AD check
            cfg_frz_direct = _make_adjoint_test_config(
                joinpath(tmpdir, "frz_direct");
                export_vtk = false, include_ks = false
            )
            mon_frz = MonitorManager(dmesh, disc, cfg_frz_direct, MPI.COMM_NULL)
            adj_frz = solve_adjoints!(
                copy(U), dmesh, disc, ws_frz, mon_frz, cfg_frz_direct, MPI.COMM_NULL;
                freeze_limiter = true
            )
            drag_frz = only([r for r in adj_frz if r.name == "bump_drag"])
            @test drag_frz.converged
            obj_pos_f = findfirst(
                orig -> cfg_frz_direct.monitors[orig].name == "bump_drag",
                mon_frz.topo_order
            )
            diff_ws_f = _build_adjoint_diff_workspace(
                dmesh, disc, mon_frz.resolved[1:obj_pos_f], obj_pos_f, cfg_frz_direct
            )
            copyto!(diff_ws_f.act.ws.Ψ, ws_frz.Ψ)
            _zero_active_buffers!(diff_ws_f.dact)
            bc_pack_f = extract_bc_params(cfg_frz_direct)
            vX_f = copy(dX_dir)
            halo_exchange!(vX_f, disc.halo_plan, MPI.COMM_NULL)
            dJ_part_f = Enzyme.autodiff(
                Enzyme.Forward,
                _evaluate_active_residual_and_objective!,
                Enzyme.Duplicated,
                Enzyme.Duplicated(copy(dmesh.raw_mesh.coords), vX_f),
                Enzyme.Duplicated(copy(bc_pack_f.values_dim), copy(dα_bc_dir)),
                Enzyme.Duplicated(diff_ws_f.act, diff_ws_f.dact),
                Enzyme.Const(U),
                Enzyme.Const(disc),
                Enzyme.Const(diff_ws_f.ctx),
                Enzyme.Const(MPI.COMM_NULL),
                Enzyme.Const(true)
            )[1]
            M1_f = build_block_csr_pattern(disc.topo, n_owned)
            assemble_jacobian_1st!(
                M1_f, U, Δτ_one, disc, MPI.COMM_NULL; include_time_term = false)
            ilu_f = BlockILU0Preconditioner(M1_f)
            factorize!(ilu_f, M1_f)
            op_fwd_f = JFNKLinearOperator(
                U, Δτ_one, disc, ws_frz; prec = ilu_f, comm = MPI.COMM_NULL,
                order = 2, include_time_term = false, exchange_halo = true,
                freeze_limiter = true
            )
            U_dot_f = zeros(Float64, 5, dmesh.n_local)
            U_dot_own = zeros(Float64, 5, n_owned)
            lin_f_cfg = LinearSolverConfig(
                cfg_frz_direct.solver.linear_solver.backend,
                "GMRES",
                100,
                cfg_frz_direct.solver.linear_solver.preconditioner,
                ConstRelativeResidualDrop(1.0e-10),
                500
            )
            cfg_fwd_f = SimulationConfig(
                cfg_frz_direct.metadata, cfg_frz_direct.mesh, cfg_frz_direct.physics,
                SolverConfig(
                    cfg_frz_direct.solver.parallel, lin_f_cfg,
                    cfg_frz_direct.solver.nonlinear_solver, cfg_frz_direct.solver.adjoint
                ),
                cfg_frz_direct.output, cfg_frz_direct.monitors
            )
            solve_linear_system!(U_dot_own, op_fwd_f, diff_ws_f.dact.R_buf, cfg_fwd_f)
            U_dot_f[:, 1:n_owned] .= U_dot_own
            halo_exchange!(U_dot_f, disc.halo_plan, MPI.COMM_NULL)
            dJ_tan_f = Enzyme.autodiff(
                Enzyme.Forward,
                _evaluate_objective_root,
                Enzyme.Duplicated,
                Enzyme.Const(diff_ws_f.ctx.mons_tuple),
                Enzyme.Const(obj_pos_f),
                Enzyme.Duplicated(zeros(Float64, obj_pos_f), zeros(Float64, obj_pos_f)),
                Enzyme.Duplicated(U, U_dot_f),
                Enzyme.Const(disc),
                Enzyme.Const(MPI.COMM_NULL)
            )[1]
            fwd_total_f = dJ_part_f + dJ_tan_f
            adj_dir_f = dot(drag_frz.dJ_dX[:, 1:n_owned], dX_dir[:, 1:n_owned]) +
                        dot([s[2] for s in drag_frz.bc_derivatives], dα_bc_dir)
            @test abs(adj_dir_f - fwd_total_f) / max(abs(fwd_total_f), 1.0e-30) < 1.0e-6

            # Verify VTK, YAML, CSV, metadata, and live adjoint convergence history artifacts
            vtu_path = joinpath(tmpdir, "main", "adjoint_bump_adjoint.vtu")
            yml_path = joinpath(tmpdir, "main", "adjoint_derivatives.yml")
            csv_path = joinpath(tmpdir, "main", "adjoint_derivatives.csv")
            hist_path = joinpath(tmpdir, "main", "adjoint_history.csv")
            ptc_hist_path = joinpath(tmpdir, "ptc", "adjoint_history.csv")
            adj_meta_path = joinpath(tmpdir, "main", "adjoint_meta.yml")
            solver_meta_path = joinpath(tmpdir, "main", "solver_meta.yml")
            mon_yml_path = joinpath(tmpdir, "main", "monitors.yml")
            @test isfile(vtu_path) && filesize(vtu_path) > 0
            @test isfile(yml_path) && isfile(csv_path)
            @test isfile(hist_path) && isfile(ptc_hist_path)
            @test isfile(adj_meta_path) && isfile(solver_meta_path) && isfile(mon_yml_path)

            adj_meta = YAML.load_file(adj_meta_path)
            @test adj_meta["status"] == "CONVERGED"
            @test adj_meta["n_objectives"] == 3 && adj_meta["n_converged"] == 3
            @test haskey(adj_meta["objectives"], "bump_drag")
            @test adj_meta["objectives"]["bump_drag"]["converged"] === true

            mon_meta = YAML.load_file(mon_yml_path)
            @test mon_meta["status"] == "CONVERGED"
            @test mon_meta["monitors"]["bump_drag"]["unit"] == "N"
            @test mon_meta["monitors"]["total_pressure_ratio"]["unit"] == "-"
            @test mon_meta["monitors"]["inlet_p0"]["output"] === false

            hist_lines = readlines(hist_path)
            @test hist_lines[1] ==
                  "objective,iter,abs_residual,rel_residual,ptc_step,cfl,wall_time_s"
            for nm in ("total_pressure_ratio", "bump_drag", "max_mach_ks")
                obj_rows = [split(ln, ',')
                            for ln in hist_lines[2:end] if startswith(ln, nm * ",")]
                @test length(obj_rows) >= 2
                @test parse(Float64, obj_rows[1][4]) == 1.0
                @test parse(Float64, obj_rows[end][4]) <= 1.0e-10
            end

            parsed = YAML.load_file(yml_path)
            @test haskey(parsed, "objectives")
            for nm in ("total_pressure_ratio", "bump_drag", "max_mach_ks")
                @test haskey(parsed["objectives"], nm)
                @test parsed["objectives"][nm]["converged"] === true
                @test haskey(
                    parsed["objectives"][nm]["bc_derivatives"],
                    "outlet.static_pressure"
                )
            end
            csv_lines = readlines(csv_path)
            @test csv_lines[1] == "objective,parameter,value,unit"
            @test length(csv_lines) == 1 + 3 * 3

            log_path = joinpath(tmpdir, "main", "solver.log")
            adj_log_path = joinpath(tmpdir, "main", "adjoint_solver.log")
            @test isfile(log_path) && isfile(adj_log_path)
            log_txt = read(log_path, String)
            adj_log_txt = read(adj_log_path, String)
            @test occursin("adjoint_solver.log", log_txt)
            @test occursin("Discrete adjoint solve finished: 3/3 converged", log_txt)
            @test !occursin("Adjoint [1/3]: total_pressure_ratio", log_txt)
            @test !occursin("Adjoint Convergence [total_pressure_ratio]:", log_txt)
            @test occursin("Adjoint [1/3]: total_pressure_ratio", adj_log_txt)
            @test occursin("Adjoint[total_pressure_ratio]:", adj_log_txt)
            @test occursin("Adjoint[bump_drag]:", adj_log_txt)
            @test occursin("Adjoint Convergence [total_pressure_ratio]:", adj_log_txt)
            @test occursin("Adjoint Convergence [bump_drag]:", adj_log_txt)
            @test occursin("Exported adjoint derivatives", adj_log_txt)
            adj_lines = split(adj_log_txt, '\n')
            hdr_pos = findfirst(l -> occursin("GMRES |", l), adj_lines)
            @test hdr_pos !== nothing
            @test findall(" | ", adj_lines[hdr_pos]) ==
                  findall(" | ", adj_lines[hdr_pos + 2])
        end

        @testset "Central Finite-Difference Check wrt outlet.static_pressure" begin
            # Warm-start from converged U with a small step so 1-ring min/max limiters stay on
            # the smooth local branch while cutting FD runtime from ~500 iterations to ~5.
            dp = 1.0
            cfg_p = _make_adjoint_test_config(
                joinpath(tmpdir, "fdp");
                p_out = 80.0e3 + dp,
                steady_tol = 1.0e-9,
                export_vtk = false,
                include_ks = false,
                first_order_startup = false,
                cfl_init = 1.0e5
            )
            cfg_m = _make_adjoint_test_config(
                joinpath(tmpdir, "fdm");
                p_out = 80.0e3 - dp,
                steady_tol = 1.0e-9,
                export_vtk = false,
                include_ks = false,
                first_order_startup = false,
                cfl_init = 1.0e5
            )
            disc_p = build_spatial_discretization(dmesh, cfg_p, MPI.COMM_NULL)
            disc_m = build_spatial_discretization(dmesh, cfg_m, MPI.COMM_NULL)
            Up = copy(U)
            Um = copy(U)
            wsp = ResidualWorkspace(dmesh)
            wsm = ResidualWorkspace(dmesh)
            mon_p = MonitorManager(dmesh, disc_p, cfg_p, MPI.COMM_NULL)
            mon_m = MonitorManager(dmesh, disc_m, cfg_m, MPI.COMM_NULL)
            rp = solve_steady!(
                Up, disc_p, wsp, cfg_p, MPI.COMM_NULL; monitor_manager = mon_p)
            rm = solve_steady!(
                Um, disc_m, wsm, cfg_m, MPI.COMM_NULL; monitor_manager = mon_m)
            @test rp.converged && rm.converged
            vp = latest_monitor_values(mon_p)
            vm = latest_monitor_values(mon_m)
            for nm in ("total_pressure_ratio", "bump_drag")
                a_res = only([r for r in sim.adjoint if r.name == nm])
                fd_pout = (vp[nm] - vm[nm]) / (2 * dp)
                adj_pout = only(
                    [v
                     for (key, v, _) in a_res.bc_derivatives
                     if
                     key == "outlet.static_pressure"]
                )
                @test abs(adj_pout - fd_pout) / max(abs(fd_pout), 1.0e-30) < 1.0e-4
            end
        end

        @testset "Transonic 70e3 Pa Average Outlet Mode Adjoint" begin
            cfg_avg = _make_adjoint_test_config(
                joinpath(tmpdir, "avg70");
                p_out = 70.0e3,
                pressure_mode = "average",
                export_vtk = false,
                include_ks = false
            )
            sim_avg = solve(cfg_avg, MPI.COMM_NULL; print_stdout = false)
            @test sim_avg.result.converged
            ws_avg = ResidualWorkspace(sim_avg.dmesh)
            dX_dir = zeros(Float64, 3, sim_avg.dmesh.n_local)
            for i in 1:(sim_avg.disc.n_owned), d in 1:3

                dX_dir[d, i] = 1.0e-3 * cos(0.47 * i + 0.61 * d)
            end
            dα_bc_dir = [100.0, 1.0, -50.0]
            for a_res in sim_avg.adjoint
                @test a_res.converged
                fwd = verify_adjoint_forward_ad(
                    sim_avg.U, sim_avg.dmesh, sim_avg.disc, ws_avg,
                    sim_avg.monitors, cfg_avg, a_res.name, dX_dir, dα_bc_dir, MPI.COMM_NULL
                )
                adj_dir = dot(a_res.dJ_dX[:, 1:(sim_avg.disc.n_owned)],
                    dX_dir[:, 1:(sim_avg.disc.n_owned)]) +
                          dot([s[2] for s in a_res.bc_derivatives], dα_bc_dir)
                @test abs(adj_dir - fwd.dJ_total) / max(abs(fwd.dJ_total), 1.0e-30) < 1.0e-6
            end
        end
    end
end

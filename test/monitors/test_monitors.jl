using Test
using Euler3DImplicit
using Euler3DImplicit: MPI, SVector, YAML, dot, evaluate_monitors, nondim_primitive, norm,
                       parse_monitors, resolve_monitors, total_enthalpy

@testset "Monitors: Field Quantities, Integrals, KS & Composite DAG" begin
    cfg_path = joinpath(
        @__DIR__, "..", "..", "examples", "bump_channel_flow", "bump_channel_flow_config.yml"
    )
    base_cfg = load_config(cfg_path)
    dmesh = distribute_mesh(base_cfg, MPI.COMM_NULL)
    disc = build_spatial_discretization(dmesh, base_cfg, MPI.COMM_NULL)
    ref = disc.ref
    gas_nd = disc.gas

    @testset "All 15 Built-in Field Quantities" begin
        ρ_dim = 1.2
        u_dim, v_dim, w_dim = 120.0, -30.0, 220.0
        p_dim = 85000.0
        T_dim = p_dim / (ρ_dim * ref.R_dim)
        W_dim = SVector(ρ_dim, u_dim, v_dim, w_dim, p_dim)
        W_nd = nondim_primitive(W_dim, ref)
        n_vec = SVector(0.0, 0.0, 1.0)

        names = available_names(AbstractFieldQuantity)
        for req_name in (
            "density", "pressure", "temperature", "mach", "total_pressure",
            "total_temperature", "entropy", "enthalpy", "total_enthalpy",
            "dynamic_pressure", "velocity_x", "velocity_y", "velocity_z",
            "velocity_mag", "normal_velocity"
        )
            @test req_name in names
        end

        q_dim(f) = evaluate_field(f, W_nd, n_vec, gas_nd) * field_reference_scale(f, ref)
        qmag = hypot(u_dim, v_dim, w_dim)
        a_dim = sqrt(ref.γ * ref.R_dim * T_dim)
        M_exp = qmag / a_dim
        isen = 1.0 + 0.5 * (ref.γ - 1.0) * M_exp^2
        cp = ref.γ * ref.R_dim / (ref.γ - 1.0)

        @test q_dim(DensityField()) ≈ ρ_dim
        @test q_dim(PressureField()) ≈ p_dim
        @test q_dim(TemperatureField()) ≈ T_dim
        @test q_dim(MachField()) ≈ M_exp
        @test q_dim(TotalPressureField()) ≈ p_dim * isen^(ref.γ / (ref.γ - 1.0))
        @test q_dim(TotalTemperatureField()) ≈ T_dim * isen
        @test q_dim(EnthalpyField()) ≈ cp * T_dim
        @test q_dim(TotalEnthalpyField()) ≈ cp * T_dim + 0.5 * qmag^2
        @test q_dim(DynamicPressureField()) ≈ 0.5 * ρ_dim * qmag^2
        @test q_dim(VelocityXField()) ≈ u_dim
        @test q_dim(VelocityYField()) ≈ v_dim
        @test q_dim(VelocityZField()) ≈ w_dim
        @test q_dim(VelocityMagField()) ≈ qmag
        @test q_dim(NormalVelocityField()) ≈ w_dim
        @test q_dim(EntropyField()) ≈
              ref.R_dim / (ref.γ - 1.0) *
              log((p_dim / ref.p_ref) / ((ρ_dim / ref.ρ_ref)^ref.γ))

        # Smooth at zero velocity
        W_zero = nondim_primitive(SVector(1.2, 0.0, 0.0, 0.0, 101325.0), ref)
        @test evaluate_field(MachField(), W_zero, n_vec, gas_nd) == 0.0
        @test evaluate_field(VelocityMagField(), W_zero, n_vec, gas_nd) == 0.0
    end

    @testset "Uniform Flow Exactness & KS Dimensional / Mesh Invariance" begin
        U_uni = Matrix{Float64}(undef, 5, dmesh.n_local)
        W_uni_dim = SVector(1.15, 0.0, 0.0, 180.0, 82000.0)
        U_uni_nd = primitive_to_conservative(nondim_primitive(W_uni_dim, ref), gas_nd)
        for i in 1:(dmesh.n_local), q in 1:5

            U_uni[q, i] = U_uni_nd[q]
        end

        mons = parse_monitors([
            Dict("name" => "p_area", "type" => "area_average", "field" => "pressure",
                "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "p_mdot", "type" => "mass_flow_average", "field" => "pressure",
                "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "p_ksmax", "type" => "surface_ks_max", "field" => "pressure",
                "patch_name" => ["FlowDomain.Outlet"], "ks_rho" => 50.0),
            Dict("name" => "p_ksmin", "type" => "surface_ks_min", "field" => "pressure",
                "patch_name" => ["FlowDomain.Outlet"], "ks_rho" => 50.0),
            Dict("name" => "M_vol", "type" => "volume_average", "field" => "mach"),
            Dict("name" => "M_ksmax", "type" => "volume_ks_max", "field" => "mach",
                "ks_rho" => 50.0),
            Dict("name" => "M_ksmin", "type" => "volume_ks_min", "field" => "mach",
                "ks_rho" => 50.0),
            Dict("name" => "V_p", "type" => "volume_integral", "field" => "pressure"),
            Dict("name" => "F_box_z", "type" => "force",
                "patch_name" => [
                    "FlowDomain.Inlet", "FlowDomain.Outlet",
                    "FlowDomain.Wall", "FlowDomain.Wall_bump"
                ],
                "direction" => [0.0, 0.0, 1.0])
        ])
        cfg = SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver,
            base_cfg.output, mons
        )
        resolved, topo_order = resolve_monitors(dmesh, disc, cfg, MPI.COMM_NULL)
        vals = evaluate_monitors(resolved, topo_order, U_uni, disc, MPI.COMM_NULL)

        T_u = W_uni_dim[5] / (W_uni_dim[1] * ref.R_dim)
        M_u = 180.0 / sqrt(ref.γ * ref.R_dim * T_u)
        V_tot = sum(disc.geom.volumes[1:(dmesh.n_owned)]) * ref.L_ref^3

        @test vals[1] ≈ 82000.0 rtol = 1e-12
        @test vals[2] ≈ 82000.0 rtol = 1e-12
        @test vals[3] ≈ 82000.0 rtol = 1e-12
        @test vals[4] ≈ 82000.0 rtol = 1e-12
        @test vals[5] ≈ M_u rtol = 1e-12
        @test vals[6] ≈ M_u rtol = 1e-12
        @test vals[7] ≈ M_u rtol = 1e-12
        @test vals[8] ≈ 82000.0 * V_tot rtol = 1e-12
        @test abs(vals[9]) < 1.0e-10 # Net uniform pressure force on closed boundary is zero
    end

    @testset "Non-Uniform Field: KS Monotonicity, Boundary Integrals & Isentropic Efficiency" begin
        U = Matrix{Float64}(undef, 5, dmesh.n_local)
        for i in 1:(dmesh.n_owned)
            z = disc.geom.coords[3, i]
            x = disc.geom.coords[1, i]
            W_i = SVector(
                1.0 + 0.05 * sin(π * z),
                0.02 * sin(π * x),
                0.0,
                0.35 + 0.1 * z,
                0.95 - 0.15 * z + 0.03 * cos(π * x)
            )
            Ui = primitive_to_conservative(W_i, gas_nd)
            for c in 1:5
                U[c, i] = Ui[c]
            end
        end
        halo_exchange!(U, disc.halo_plan, MPI.COMM_NULL)

        mons = parse_monitors([
            Dict("name" => "inlet_mdot", "type" => "mass_flow",
                "patch_name" => ["FlowDomain.Inlet"]),
            Dict("name" => "inlet_mdot_abs", "type" => "abs",
                "operand" => "inlet_mdot"),
            Dict("name" => "outlet_mdot", "type" => "mass_flow",
                "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "inlet_p0", "type" => "mass_flow_average",
                "field" => "total_pressure", "patch_name" => ["FlowDomain.Inlet"]),
            Dict("name" => "outlet_p0", "type" => "mass_flow_average",
                "field" => "total_pressure", "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "inlet_T0", "type" => "mass_flow_average",
                "field" => "total_temperature", "patch_name" => ["FlowDomain.Inlet"]),
            Dict("name" => "outlet_T0", "type" => "mass_flow_average",
                "field" => "total_temperature", "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "p0_ratio", "type" => "ratio",
                "numerator" => "outlet_p0", "denominator" => "inlet_p0"),
            Dict("name" => "T0_ratio", "type" => "ratio",
                "numerator" => "outlet_T0", "denominator" => "inlet_T0"),
            Dict("name" => "p0_isen_term", "type" => "power",
                "operand" => "p0_ratio", "exponent" => (ref.γ - 1.0) / ref.γ),
            Dict("name" => "isen_num", "type" => "linear_combination",
                "operands" => ["p0_isen_term"], "weights" => [1.0], "offset" => -1.0),
            Dict("name" => "isen_den", "type" => "linear_combination",
                "operands" => ["T0_ratio"], "weights" => [1.0], "offset" => -1.0),
            Dict("name" => "eta_s", "type" => "ratio",
                "numerator" => "isen_num", "denominator" => "isen_den"),
            Dict("name" => "p_out_max", "type" => "surface_max",
                "field" => "pressure", "patch_name" => ["FlowDomain.Outlet"]),
            Dict("name" => "p_out_ks10", "type" => "surface_ks_max",
                "field" => "pressure", "patch_name" => ["FlowDomain.Outlet"], "ks_rho" =>
                    10.0),
            Dict("name" => "p_out_ks200", "type" => "surface_ks_max",
                "field" => "pressure", "patch_name" => ["FlowDomain.Outlet"], "ks_rho" =>
                    200.0),
            Dict("name" => "M_vol_min", "type" => "volume_min", "field" => "mach"),
            Dict("name" => "M_vol_ks10", "type" => "volume_ks_min", "field" => "mach",
                "ks_rho" => 10.0),
            Dict("name" => "M_vol_ks200", "type" => "volume_ks_min", "field" => "mach",
                "ks_rho" => 200.0),
            Dict("name" => "p_in_area", "type" => "area_average",
                "field" => "pressure", "patch_name" => ["FlowDomain.Inlet"])
        ])
        cfg = SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, base_cfg.solver,
            base_cfg.output, mons
        )
        resolved, topo_order = resolve_monitors(dmesh, disc, cfg, MPI.COMM_NULL)
        vals = evaluate_monitors(resolved, topo_order, U, disc, MPI.COMM_NULL)
        by_name = Dict(mons[k].name => vals[k] for k in eachindex(mons))

        # Exact match against compute_boundary_integrals
        bints = compute_boundary_integrals(U, disc, MPI.COMM_NULL)
        @test by_name["inlet_mdot"] < 0.0
        @test by_name["inlet_mdot_abs"] ≈ abs(by_name["inlet_mdot"]) rtol = 1e-13
        @test by_name["inlet_mdot"] ≈ bints["inlet"].mass_flow rtol = 1e-13
        @test by_name["outlet_mdot"] ≈ bints["outlet"].mass_flow rtol = 1e-13
        @test by_name["p_in_area"] ≈ bints["inlet"].mean_p rtol = 1e-13

        # Composite formula matches hand-computed isentropic efficiency
        exp_eta = ((by_name["outlet_p0"] / by_name["inlet_p0"])^((ref.γ - 1.0) / ref.γ) -
                   1.0) /
                  (by_name["outlet_T0"] / by_name["inlet_T0"] - 1.0)
        @test by_name["eta_s"] ≈ exp_eta rtol = 1e-13

        # KS monotonicity & bounding
        @test by_name["p_out_ks10"] < by_name["p_out_ks200"] <= by_name["p_out_max"] + 1e-8
        @test by_name["M_vol_min"] - 1e-12 <= by_name["M_vol_ks200"] < by_name["M_vol_ks10"]
    end

    @testset "MonitorManager CSV Recording inside solve_steady!" begin
        tmp = mktempdir()
        mons = parse_monitors([
            Dict("name" => "inlet_mdot_raw", "type" => "mass_flow",
                "patch_name" => ["FlowDomain.Inlet"], "output" => false),
            Dict("name" => "inlet_mdot", "type" => "abs",
                "operand" => "inlet_mdot_raw"),
            Dict("name" => "bump_fz", "type" => "force",
                "patch_name" => ["FlowDomain.Wall_bump"], "direction" => [0.0, 0.0, 1.0]),
            Dict("name" => "outlet_p0", "type" => "mass_flow_average",
                "field" => "total_pressure", "patch_name" => ["FlowDomain.Outlet"],
                "output" => false)
        ])
        lin_cfg = base_cfg.solver.linear_solver
        nl = base_cfg.solver.nonlinear_solver
        nl_short = NonlinearSolverConfig(
            nl.ptc, nl.line_search, nl.preconditioner_lagging,
            nl.limiter_freezing, nl.first_order_startup,
            ConstRelativeResidualDrop(1e-10), 4
        )
        sol_short = SolverConfig(base_cfg.solver.parallel, lin_cfg, nl_short)
        out_cfg = OutputConfig(
            Dict("directory" => tmp, "write_vtk" => false, "terminal_plot" => false,
                "monitor_interval" => 2);
            base_dir = tmp,
            case_name = "mon_test"
        )
        cfg = SimulationConfig(
            base_cfg.metadata, base_cfg.mesh, base_cfg.physics, sol_short, out_cfg, mons
        )
        res = solve(cfg, MPI.COMM_NULL; print_stdout = false)
        @test res.monitors !== nothing
        mon_csv = joinpath(tmp, "monitor_history.csv")
        @test isfile(mon_csv)
        lines = readlines(mon_csv)
        # Iter 0, 2, and final iter 4 => header + 3 rows
        @test length(lines) == 4
        # output=false monitors (inlet_mdot_raw, outlet_p0) must be excluded from CSV
        @test lines[1] == "iter,inlet_mdot,bump_fz"
        latest = latest_monitor_values(res.monitors)
        @test haskey(latest, "bump_fz") &&
              latest["inlet_mdot"] ≈ abs(latest["inlet_mdot_raw"])
        @test isfinite(latest["outlet_p0"])

        mon_yml = joinpath(tmp, "monitors.yml")
        @test isfile(mon_yml)
        parsed_mon = YAML.load_file(mon_yml)
        @test parsed_mon["status"] == "STOPPED"
        @test parsed_mon["iteration"] == res.result.n_iters
        @test parsed_mon["monitors"]["inlet_mdot_raw"]["unit"] == "kg/s"
        @test parsed_mon["monitors"]["inlet_mdot_raw"]["output"] === false
        @test parsed_mon["monitors"]["inlet_mdot"]["unit"] == "kg/s"
        @test parsed_mon["monitors"]["bump_fz"]["unit"] == "N"
        @test parsed_mon["monitors"]["outlet_p0"]["unit"] == "Pa"
        @test parsed_mon["monitors"]["bump_fz"]["value"] ≈ latest["bump_fz"]
    end
end

using Test
using Euler3DImplicit: Active, Duplicated, Enzyme, Forward, MPI, Reverse, SVector,
                       build_local_distributed_mesh, compute_reference_scales,
                       conservative_to_primitive!, convective_flux, dot,
                       extract_partition_submeshes, match_periodic_interfaces,
                       nondim_conservative, nondim_gas, nondim_primitive, norm,
                       partition_mesh, redim_conservative, redim_primitive, total_energy,
                       total_enthalpy

@testset "Physics: EOS, Nondim, HLLC & BCs" begin
    @testset "Ideal Gas EOS & State Conversions" begin
        gas = GasProperties(1.4, 287.058)
        W = SVector(1.225, 120.0, -35.0, 20.0, 101325.0)
        U = primitive_to_conservative(W, gas)
        W_back = conservative_to_primitive(U, gas)
        @test maximum(abs, W_back - W) < 1.0e-11
        @test pressure(U, gas) ≈ W[5]
        @test sound_speed(W, gas) ≈ sqrt(1.4 * 101325.0 / 1.225)
        @test total_energy(W, gas) ≈ U[5]
        @test total_enthalpy(W, gas) ≈ (U[5] + W[5]) / W[1]

        W_mat = Matrix{Float64}(undef, 5, 3)
        U_mat = hcat(Vector(U), Vector(U), Vector(U))
        conservative_to_primitive!(W_mat, U_mat, gas)
        @test maximum(abs, W_mat[:, 2] .- Vector(W)) < 1.0e-11
    end

    @testset "Reference Scales & Nondimensionalization" begin
        cfg_path = joinpath(
            @__DIR__,
            "..",
            "..",
            "examples",
            "bump_channel_flow",
            "bump_channel_flow_config.yml"
        )
        cfg = load_config(cfg_path)
        mesh = read_mesh(cfg)
        mappings = match_periodic_interfaces(mesh, cfg)
        red, part = partition_mesh(mesh, mappings, 1)
        sub = extract_partition_submeshes(mesh, red, part, 1)[1]
        dmesh = build_local_distributed_mesh(sub, red.n_dofs)

        ref = compute_reference_scales(cfg, dmesh)
        @test ref.L_ref ≈ 1.0 atol = 1.0e-12
        @test ref.p_ref ≈ 101325.0
        @test ref.T_ref ≈ 300.0
        gas_nd = nondim_gas(ref)
        @test gas_nd.R == 1.0

        W_dim = SVector(ref.ρ_ref, 100.0, -20.0, 50.0, 90000.0)
        @test maximum(abs, redim_primitive(nondim_primitive(W_dim, ref), ref) - W_dim) <=
              1.0e-14 * norm(W_dim)
        U_dim = primitive_to_conservative(W_dim, GasProperties(cfg.physics.fluid))
        @test maximum(
            abs,
            redim_conservative(nondim_conservative(U_dim, ref), ref) - U_dim
        ) <= 1.0e-14 * norm(U_dim)

        # Multi-inlet auto reference emits a warning and falls back to first inlet.
        in1 = InletBC(
            "in1", ["FlowDomain.Inlet"], 120000.0, 320.0, "normal_to_patch")
        in2 = InletBC(
            "in2", ["FlowDomain.Outlet"], 90000.0, 290.0, "normal_to_patch")
        phys_multi = PhysicsConfig(
            cfg.physics.equation,
            cfg.physics.fluid,
            ReferenceStateConfig(),
            2,
            cfg.physics.gradient,
            cfg.physics.flux,
            cfg.physics.limiter,
            AbstractBoundaryCondition[in1, in2],
            cfg.physics.initial_conditions
        )
        cfg_multi = SimulationConfig(cfg.metadata, cfg.mesh, phys_multi, cfg.solver)
        ref_multi = @test_logs (:warn, r"Multiple InletBC") compute_reference_scales(
            cfg_multi,
            dmesh
        )
        @test ref_multi.p_ref ≈ 120000.0
    end

    @testset "3D HLLC Riemann Solver Properties" begin
        gas = GasProperties(1.4, 1.0)
        flux = HLLCFlux()
        S = SVector(0.3, -0.4, 0.5)
        W = SVector(1.1, 0.4, -0.2, 0.7, 1.0)

        # Consistency: F_HLLC(W, W, S) == F_conv(W, S)
        @test maximum(abs, compute_flux(flux, W, W, S, gas) -
                           convective_flux(W, S, gas)) <
              1.0e-14

        # Conservation / antisymmetry: F(WL, WR, S) == -F(WR, WL, -S)
        WL = SVector(1.0, 0.6, 0.1, -0.2, 1.2)
        WR = SVector(0.7, -0.2, 0.3, 0.1, 0.6)
        f_lr = compute_flux(flux, WL, WR, S, gas)
        f_rl = compute_flux(flux, WR, WL, -S, gas)
        @test maximum(abs, f_lr + f_rl) < 1.0e-14

        # Rotational invariance around z-axis
        θ = 0.73
        Q = [cos(θ) -sin(θ) 0.0
             sin(θ) cos(θ) 0.0
             0.0 0.0 1.0]
        rot_vec(v) = SVector{3, Float64}(Q * Vector(v))
        rot_W(st) = begin
            u = rot_vec(SVector(st[2], st[3], st[4]))
            SVector(st[1], u[1], u[2], u[3], st[5])
        end
        f_rot = compute_flux(flux, rot_W(WL), rot_W(WR), rot_vec(S), gas)
        @test f_rot[1] ≈ f_lr[1] atol = 1.0e-14
        @test f_rot[5] ≈ f_lr[5] atol = 1.0e-14
        mom_rot = SVector(f_rot[2], f_rot[3], f_rot[4])
        @test maximum(abs, mom_rot - rot_vec(SVector(f_lr[2], f_lr[3], f_lr[4]))) < 1.0e-14
    end

    @testset "Boundary Conditions & Not-Implemented Guards" begin
        gas = GasProperties(1.4, 1.0)
        n = SVector(0.0, 0.0, -1.0)

        # Inlet AD-smoothness at stagnation (u = 0, p = p0, T = T0)
        inlet = InletBC("in", String[], 1.0, 1.0, "normal_to_patch")
        W_stag = SVector(1.0, 0.0, 0.0, 0.0, 1.0)
        Wb = Euler3DImplicit._inlet_boundary_state(W_stag, n, inlet, gas)
        @test maximum(abs, Wb - W_stag) < 1.0e-14

        # Exact isentropic subsonic inflow (M = 0.5) must be a fixed point of InletBC.
        M_in = 0.5
        isen_in = 1.0 + 0.5 * gas.γm1 * M_in^2
        T_in = 1.0 / isen_in
        p_in = 1.0 / isen_in^(gas.γ * gas.inv_γm1)
        ρ_in = p_in / (gas.R * T_in)
        w_in = M_in * sqrt(gas.γ * gas.R * T_in)
        W_isen = SVector(ρ_in, 0.0, 0.0, w_in, p_in)
        Wb_isen = Euler3DImplicit._inlet_boundary_state(W_isen, n, inlet, gas)
        @test maximum(abs, Wb_isen - W_isen) < 1.0e-13

        # Zero-velocity reduced interior temperature/pressure induces strict inward flow (Wb[4] > 0).
        W_rest_low = SVector(1.0, 0.0, 0.0, 0.0, 0.8)
        Wb_rest = Euler3DImplicit._inlet_boundary_state(W_rest_low, n, inlet, gas)
        @test Wb_rest[4] > 0.1 && Wb_rest[5] < 1.0 && Wb_rest[1] > 0.0

        # Subsonic inlet inflow with p_i < p0
        W_sub = SVector(0.9, 0.0, 0.0, 0.4, 0.85)
        Wb_sub = Euler3DImplicit._inlet_boundary_state(W_sub, n, inlet, gas)
        @test Wb_sub[4] > 0.0 && Wb_sub[5] < 1.0 && Wb_sub[1] > 0.0

        # Outlet: subsonic, supersonic, and backflow
        n_out = SVector(0.0, 0.0, 1.0)
        Wb_out_sub = Euler3DImplicit._outlet_boundary_state(
            SVector(1.0, 0.0, 0.0, 0.5, 0.9),
            n_out,
            0.8,
            0.95,
            gas
        )
        @test Wb_out_sub[5] ≈ 0.8

        W_sup = SVector(1.0, 0.0, 0.0, 2.5, 0.8)
        @test Euler3DImplicit._outlet_boundary_state(W_sup, n_out, 0.5, 0.95, gas) == W_sup

        # Outlet backflow (Mn < 0): normal total-condition inflow reusing inlet characteristics
        W_bf = SVector(0.92, 0.15, -0.1, -0.25, 0.78)
        Wb_back = Euler3DImplicit._outlet_boundary_state(W_bf, n_out, 0.85, 0.96, gas)
        inlet_equiv = InletBC("bf_equiv", String[], 0.85, 0.96, "normal_to_patch")
        @test maximum(abs, Wb_back - Euler3DImplicit._inlet_boundary_state(
            W_bf, n_out, inlet_equiv, gas)) < 1.0e-14
        @test abs(Wb_back[2]) < 1.0e-14 && abs(Wb_back[3]) < 1.0e-14
        @test Wb_back[4] < 0.0 && 0.0 < Wb_back[5] < 0.85 && Wb_back[1] > 0.0
        M2_bf = (Wb_back[2]^2 + Wb_back[3]^2 + Wb_back[4]^2) * Wb_back[1] /
                (gas.γ * Wb_back[5])
        isen_bf = 1.0 + 0.5 * gas.γm1 * M2_bf
        @test Wb_back[5] * isen_bf^(gas.γ * gas.inv_γm1) ≈ 0.85 rtol = 1.0e-13
        @test (Wb_back[5] / (gas.R * Wb_back[1])) * isen_bf ≈ 0.96 rtol = 1.0e-13

        # Stagnation continuity at Mn -> 0-
        W_bf_rest = SVector(0.8 / 0.96, 0.0, 0.0, -1.0e-12, 0.8)
        Wb_bf_rest = Euler3DImplicit._outlet_boundary_state(
            W_bf_rest, n_out, 0.8, 0.96, gas)
        @test Wb_bf_rest[1] ≈ 0.8 / 0.96 atol = 1.0e-10
        @test Wb_bf_rest[5] ≈ 0.8 atol = 1.0e-10
        @test abs(Wb_bf_rest[4]) < 1.0e-10

        # Enzyme forward & reverse AD differentiability across Mn < 0 backflow
        f_bf(Wi_v) = compute_flux(
            HLLCFlux(),
            Wi_v,
            Euler3DImplicit._outlet_boundary_state(Wi_v, n_out, 0.85, 0.96, gas),
            n_out,
            gas
        )
        dW_dir = SVector(0.05, 0.02, -0.01, -0.03, 0.04)
        df_fwd = Enzyme.autodiff(Forward, f_bf, Duplicated(W_bf, dW_dir))[1]
        eps_fd = 1.0e-7
        df_fd = (f_bf(W_bf + eps_fd * dW_dir) - f_bf(W_bf - eps_fd * dW_dir)) /
                (2.0 * eps_fd)
        @test maximum(abs, df_fwd - df_fd) / max(norm(df_fd), 1.0e-30) < 1.0e-6
        w_seed = SVector(0.3, -0.2, 0.1, 0.4, -0.5)
        g_bf(Wi_v) = dot(w_seed, f_bf(Wi_v))
        g_grad = Enzyme.autodiff(Reverse, g_bf, Active, Active(W_bf))[1][1]
        @test abs(dot(g_grad, dW_dir) - dot(w_seed, df_fwd)) /
              max(abs(dot(w_seed, df_fwd)), 1.0e-30) < 1.0e-12

        # Nondim BC consistency for SupersonicInletBC and FarfieldBC
        ref = ReferenceScales(1.0, 101325.0, 300.0, IdealAir(1.4, 287.058))
        sup_in = SupersonicInletBC(
            "sup", ["in"], 2.0, 101325.0, 300.0, SVector(0.0, 0.0, 3.0))
        sup_nd = Euler3DImplicit._nondim_bc(sup_in, ref)
        W_sup_nd = Euler3DImplicit._freestream_primitive_state(
            sup_nd.mach,
            sup_nd.pressure,
            sup_nd.temperature,
            sup_nd.direction,
            gas,
            Float64
        )
        @test W_sup_nd[1] ≈ 1.0
        @test W_sup_nd[4] ≈ 2.0 * sqrt(1.4)
        @test W_sup_nd[5] ≈ 1.0

        # Reserved unimplemented methods throw immediately
        ff_nrbc = FarfieldBC(
            "ff", ["p"], 0.5, 101325.0, 300.0, SVector(1.0, 0.0, 0.0), "nrbc_1d")
        @test_throws ErrorException Euler3DImplicit._nondim_bc(ff_nrbc, ref)

        # Average-pressure outlet (pure β = 0): exact area-mean & profile preservation
        p_t1 = Euler3DImplicit._outlet_target_pressure(0.95, 0.85, 0.80, true)
        p_t2 = Euler3DImplicit._outlet_target_pressure(0.75, 0.85, 0.80, true)
        @test 0.5 * (p_t1 + p_t2) ≈ 0.80
        @test abs(p_t1 - p_t2) ≈ (0.95 - 0.75)
        @test Euler3DImplicit._outlet_target_pressure(0.85, 0.85, 0.80, true) ≈ 0.80
        @test Euler3DImplicit._outlet_target_pressure(0.95, 0.85, 0.80, false) ≈ 0.80
        @test Euler3DImplicit._outlet_target_pressure(0.01, 0.90, 0.80, true) ≈
              1.0e-6 * 0.80
    end
end

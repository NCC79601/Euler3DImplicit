using Test
using Euler3DImplicit: CGNS_TETRA_4, CGNS_TRI_3, SVector, build_local_distributed_mesh,
                       build_wlsq_operators, compute_gradients!, compute_reference_scales,
                       compute_residual_1st!, compute_residual_2nd!,
                       extract_partition_submeshes, match_periodic_interfaces,
                       nondimensionalize_geometry, partition_mesh

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) ||
    include(joinpath(@__DIR__, "..", "test_resources.jl"))

function _make_single_tet_mesh()
    coords = [0.0 1.0 0.0 0.0
              0.0 0.0 1.0 0.0
              0.0 0.0 0.0 1.0]
    patches = Dict(
        "x0" => BoundaryPatch("x0", UInt8[CGNS_TRI_3], [1, 4, 3], [1, 4]),
        "y0" => BoundaryPatch("y0", UInt8[CGNS_TRI_3], [1, 2, 4], [1, 4]),
        "z0" => BoundaryPatch("z0", UInt8[CGNS_TRI_3], [1, 3, 2], [1, 4]),
        "hyp" => BoundaryPatch("hyp", UInt8[CGNS_TRI_3], [2, 3, 4], [1, 4])
    )
    return RawMesh{Float64}(
        coords,
        UInt8[CGNS_TETRA_4],
        [1, 2, 3, 4],
        [1, 5],
        patches
    )
end

@testset "Discretization: WLSQ, Nishikawa R3 & Residual Kernels" begin
    cfg = load_config(BUMP_FLOW_CONFIG)
    mesh = read_mesh(cfg)
    mappings = match_periodic_interfaces(mesh, cfg)
    red, part = partition_mesh(mesh, mappings, 1)
    sub = extract_partition_submeshes(mesh, red, part, 1)[1]
    dmesh = build_local_distributed_mesh(sub, red.n_dofs)

    @testset "WLSQ Linear Exactness (Weighted & Unweighted)" begin
        ref = compute_reference_scales(cfg, dmesh)
        geom_nd = nondimensionalize_geometry(dmesh.geom, ref)

        # Synthetic linear field W_q(x) = c_q + g_q ⋅ x
        grads_exact = [
            SVector(0.4, -0.2, 0.1),
            SVector(-0.3, 0.5, 0.2),
            SVector(0.1, 0.2, -0.4),
            SVector(0.7, -0.1, 0.3),
            SVector(-0.2, 0.3, 0.6)
        ]
        W = Matrix{Float64}(undef, 5, dmesh.n_local)
        for i in 1:(dmesh.n_local)
            x = SVector(geom_nd.coords[1, i], geom_nd.coords[2, i], geom_nd.coords[3, i])
            for q in 1:5
                W[q, i] = (1.0 + 0.1 * q) + sum(grads_exact[q] .* x)
            end
        end

        for gcfg in (WLSQGradientConfig(true, 1.0, "qr"), WLSQGradientConfig(false, 0.0, "qr"))
            phys_g = PhysicsConfig(
                cfg.physics.equation,
                cfg.physics.fluid,
                cfg.physics.reference_state,
                cfg.physics.accuracy_order,
                gcfg,
                cfg.physics.flux,
                cfg.physics.limiter,
                cfg.physics.boundary_conditions,
                cfg.physics.initial_conditions
            )
            cfg_g = SimulationConfig(cfg.metadata, cfg.mesh, phys_g, cfg.solver)
            ops = build_wlsq_operators(dmesh, geom_nd, cfg_g)
            ∇W = zeros(Float64, 3, 5, dmesh.n_local)
            compute_gradients!(∇W, W, ops)
            @test (@allocated compute_gradients!(∇W, W, ops)) == 0
            max_err = 0.0
            for i in 1:(dmesh.n_owned), q in 1:5

                g_num = SVector(∇W[1, q, i], ∇W[2, q, i], ∇W[3, q, i])
                max_err = max(max_err, maximum(abs, g_num - grads_exact[q]))
            end
            @test max_err < 1.0e-12
        end
    end

    @testset "Nishikawa R3 & Venkatakrishnan Limiters" begin
        r3 = NishikawaR3Limiter(1.0, 1.0e-30)
        vk = VenkatakrishnanLimiter(1.0, 1.0e-30)
        ϵ = 1.0e-6

        # Exact R3 properties: a > 2b -> 1; 0 <= ϕ <= 1; C^1 continuity at a = 2b
        @test limiter_phi(r3, 2.5, 1.0, ϵ) == 1.0
        @test limiter_phi(r3, 2.0, 1.0, ϵ) ≈ 1.0 atol = 1.0e-15
        @test 0.0 <= limiter_phi(r3, 0.5, 1.0, ϵ) <= 1.0
        @test limiter_phi(r3, 0.0, 0.0, ϵ) == 1.0

        # Check left derivative at a = 2b approaches 0
        h = 1.0e-6
        slope_left = (limiter_phi(r3, 2.0, 1.0, 0.0) - limiter_phi(r3, 2.0 - h, 1.0, 0.0)) /
                     h
        @test abs(slope_left) < 1.0e-5

        # At a = b (r = 1), R3 = 5/6 > VK = 3/4; both return 1 at a = 2b.
        @test limiter_phi(r3, 1.0, 1.0, 0.0) ≈ 5.0 / 6.0 atol = 1.0e-14
        @test limiter_phi(vk, 1.0, 1.0, 0.0) ≈ 0.75 atol = 1.0e-14
        @test limiter_phi(vk, 2.5, 1.0, 0.0) == 1.0
    end

    @testset "Free-Stream Preservation & Zero-Allocation Hot Loops" begin
        # 1. Stagnation free-stream on bump_channel_flow (with outlet pressure == p0)
        bcs_eq = AbstractBoundaryCondition[
            cfg.physics.boundary_conditions[1],
            OutletBC("outlet", ["FlowDomain.Outlet"], 101325.0, 300.0, "uniform"),
            cfg.physics.boundary_conditions[3]
        ]
        phys_fs = PhysicsConfig(
            cfg.physics.equation,
            cfg.physics.fluid,
            cfg.physics.reference_state,
            2,
            cfg.physics.gradient,
            cfg.physics.flux,
            cfg.physics.limiter,
            bcs_eq,
            cfg.physics.initial_conditions
        )
        cfg_fs = SimulationConfig(cfg.metadata, cfg.mesh, phys_fs, cfg.solver)

        disc = build_spatial_discretization(dmesh, cfg_fs)
        @test occursin("SpatialDiscretization{Float64}(", sprint(show, disc))
        ws = ResidualWorkspace(dmesh)
        U = Matrix{Float64}(undef, 5, dmesh.n_local)
        initialize_flow!(U, cfg_fs, disc)
        R = zeros(Float64, 5, dmesh.n_owned)

        compute_residual_1st!(R, U, disc, ws)
        @test maximum(abs, R) < 1.0e-13

        compute_residual_2nd!(R, U, disc, ws)
        @test maximum(abs, R) < 1.0e-13
        @test all(==(1.0), @view ws.Ψ[:, 1:(disc.n_owned)])

        # Zero heap allocations on serial residual kernels (no MPI buffers involved)
        @test (@allocated compute_residual_1st!(R, U, disc, ws; exchange_halo = false)) == 0
        @test (@allocated compute_residual_2nd!(R, U, disc, ws; exchange_halo = false)) == 0

        # 2. Arbitrary supersonic/subsonic uniform flow on single tet with all-farfield BCs
        tet_mesh = _make_single_tet_mesh()
        red1, part1 = partition_mesh(tet_mesh, PeriodicMapping[], 1)
        sub1 = extract_partition_submeshes(tet_mesh, red1, part1, 1)[1]
        dmesh1 = build_local_distributed_mesh(sub1, red1.n_dofs)
        ff_bcs = AbstractBoundaryCondition[
            FarfieldBC(
            "all_ff",
            ["x0", "y0", "z0", "hyp"],
            0.65,
            101325.0,
            300.0,
            SVector(0.4, -0.3, 0.8),
            "riemann"
        ),
        ]
        a_inf = sqrt(1.4 * 287.058 * 300.0)
        u_inf = 0.65 * a_inf * Euler3DImplicit.normalize(SVector(0.4, -0.3, 0.8))
        phys1 = PhysicsConfig(
            EulerEquation(),
            IdealAir(1.4, 287.058),
            ReferenceStateConfig(),
            2,
            WLSQGradientConfig(true, 1.0, "qr"),
            HLLCFlux(),
            NishikawaR3Limiter(1.0, 1.0e-30),
            ff_bcs,
            UniformIC(u_inf, 101325.0, 300.0)
        )
        cfg1 = SimulationConfig(cfg.metadata, cfg.mesh, phys1, cfg.solver)
        disc1 = build_spatial_discretization(dmesh1, cfg1)
        ws1 = ResidualWorkspace(dmesh1)
        U1 = Matrix{Float64}(undef, 5, dmesh1.n_local)
        initialize_flow!(U1, cfg1, disc1)
        R1 = zeros(Float64, 5, dmesh1.n_owned)
        compute_residual_2nd!(R1, U1, disc1, ws1)
        @test maximum(abs, R1) < 1.0e-13
    end
end

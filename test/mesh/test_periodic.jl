using Test
using Euler3DImplicit: CGNS_TRI_3, SVector, match_periodic_interfaces,
                       match_translational_periodic

@testset "Translational Periodic Matching" begin
    @testset "Synthetic Patch Matching & Bijection Guard" begin
        # 2x2 vertices on y = 0.0 (nodes 1..4) and y = 0.5 (nodes 5..8)
        coords = [0.0 1.0 0.0 1.0 0.0 1.0 0.0 1.0
                  0.0 0.0 0.0 0.0 0.5 0.5 0.5 0.5
                  0.0 0.0 1.0 1.0 0.0 0.0 1.0 1.0]
        p_low = BoundaryPatch(
            "Low",
            UInt8[CGNS_TRI_3, CGNS_TRI_3],
            [1, 2, 4, 1, 4, 3],
            [1, 4, 7]
        )
        p_high = BoundaryPatch(
            "High",
            UInt8[CGNS_TRI_3, CGNS_TRI_3],
            [5, 6, 8, 5, 8, 7],
            [1, 4, 7]
        )
        mesh = RawMesh{Float64}(
            coords,
            UInt8[],
            Int[],
            Int[1],
            Dict("Low" => p_low, "High" => p_high)
        )

        iface_auto = TranslationalPeriodicConfig(
            "per_auto",
            nothing,
            PatchSideConfig("dom", ["Low"]),
            PatchSideConfig("dom", ["High"])
        )
        mp_auto = match_translational_periodic(mesh, iface_auto)
        @test mp_auto.pitch ≈ SVector(0.0, 0.5, 0.0) atol = 1.0e-14
        @test mp_auto.master_nodes == [1, 2, 3, 4]
        @test mp_auto.slave_nodes == [5, 6, 7, 8]
        @test mp_auto.max_error < 1.0e-14

        iface_bad_pitch = TranslationalPeriodicConfig(
            "per_bad",
            SVector(0.0, 1.0, 0.0),
            PatchSideConfig("dom", ["Low"]),
            PatchSideConfig("dom", ["High"])
        )
        @test_throws ErrorException match_translational_periodic(mesh, iface_bad_pitch)
    end

    @testset "Bump Channel Flow CGNS Periodic Matching" begin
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

        @test length(mappings) == 1
        mp = mappings[1]
        @test mp.name == "periodic_interface"
        @test mp.pitch ≈ SVector(0.0, 0.3, 0.0) atol = 1.0e-12
        @test length(mp.master_nodes) == 527
        @test length(mp.slave_nodes) == 527
        @test allunique(mp.master_nodes)
        @test allunique(mp.slave_nodes)
        @test isempty(intersect(mp.master_nodes, mp.slave_nodes))
        @test mp.max_error < 1.0e-12
    end
end

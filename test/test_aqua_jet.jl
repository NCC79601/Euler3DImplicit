using Test
using Aqua
using JET

@testset "Package Hygiene & Static Analysis (Aqua & JET)" begin
    @testset "Aqua.test_all" begin
        Aqua.test_all(Euler3DImplicit; ambiguities = false)
    end

    @testset "JET Type Stability on Mesh & Geometry Hot Accessors" begin
        coords = [0.0 1.0 0.0 0.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0]
        patch = BoundaryPatch("tri", UInt8[CGNS_TRI_3], [1, 2, 3], [1, 4])
        mesh = RawMesh{Float64}(
            coords,
            UInt8[CGNS_TETRA_4],
            [1, 2, 3, 4],
            [1, 5],
            Dict("tri" => patch)
        )
        topo, geom = compute_median_dual(mesh)

        JET.@test_opt node_coord(mesh, 1)
        JET.@test_opt cell_vertices(mesh, 1)
        JET.@test_opt patch_face_vertices(patch, 1)
        JET.@test_opt Euler3DImplicit.cgns_num_nodes(CGNS_TETRA_4)
        JET.@test_opt compute_gcl_residuals(topo, geom)
    end
end

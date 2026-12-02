using Test
using Aqua
using JET
using Euler3DImplicit: SVector

@testset "Package Hygiene & Static Analysis (Aqua & JET)" begin
    @testset "Aqua.test_all" begin
        Aqua.test_all(Euler3DImplicit; ambiguities = false)
    end

    @testset "JET Type Stability on Mesh & Discretization Hot Kernels" begin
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

        plan = HaloPlan(
            1,
            1,
            SVector{3, Float64}[],
            Int[],
            Int[],
            Int[],
            Int[],
            Vector{Int}[],
            Int[],
            Vector{Int}[],
            Vector{Int}[]
        )
        arr = zeros(Float64, 5, 1)
        JET.@test_opt halo_exchange!(arr, plan, Euler3DImplicit.MPI.COMM_NULL)
        JET.@test_opt halo_accumulate!(arr, plan, Euler3DImplicit.MPI.COMM_NULL)

        gas = GasProperties(1.4, 1.0)
        W = SVector(1.0, 0.2, -0.1, 0.3, 1.0)
        S = SVector(0.1, 0.2, 0.3)
        JET.@test_opt primitive_to_conservative(W, gas)
        JET.@test_opt conservative_to_primitive(primitive_to_conservative(W, gas), gas)
        JET.@test_opt convective_flux(W, S, gas)
        JET.@test_opt compute_flux(HLLCFlux(), W, W, S, gas)
        JET.@test_opt limiter_phi(NishikawaR3Limiter(1.0, 1.0e-30), 0.5, 1.0, 1.0e-6)
        JET.@test_opt Euler3DImplicit._inlet_boundary_state(
            W,
            SVector(0.0, 0.0, -1.0),
            InletBC("in", String[], 1.0, 1.0, "normal_to_patch"),
            gas
        )
    end
end

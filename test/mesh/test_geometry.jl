using Test
using Euler3DImplicit: CGNS_TETRA_4, CGNS_TRI_3, SVector, cell_vertices,
                       compute_gcl_residuals, compute_median_dual, cross, dot,
                       match_periodic_interfaces, n_edges, node_coord

@testset "Median-Dual Geometry & GCL" begin
    @testset "Single Unit Tetrahedron Analytic Verification" begin
        coords = [0.0 1.0 0.0 0.0
                  0.0 0.0 1.0 0.0
                  0.0 0.0 0.0 1.0]
        patches = Dict(
            "x0" => BoundaryPatch("x0", UInt8[CGNS_TRI_3], [1, 4, 3], [1, 4]),
            "y0" => BoundaryPatch("y0", UInt8[CGNS_TRI_3], [1, 2, 4], [1, 4]),
            "z0" => BoundaryPatch("z0", UInt8[CGNS_TRI_3], [1, 3, 2], [1, 4]),
            "hyp" => BoundaryPatch("hyp", UInt8[CGNS_TRI_3], [2, 3, 4], [1, 4])
        )
        mesh = RawMesh{Float64}(
            coords,
            UInt8[CGNS_TETRA_4],
            [1, 2, 3, 4],
            [1, 5],
            patches
        )
        topo, geom = compute_median_dual(mesh)

        @test n_edges(topo) == 6
        @test all(v -> isapprox(v, 1.0 / 24.0; atol = 1.0e-15), geom.volumes)
        @test sum(geom.volumes) ≈ 1.0 / 6.0 atol = 1.0e-15

        gcl = compute_gcl_residuals(topo, geom)
        @test maximum(abs, gcl) < 1.0e-15
    end

    @testset "Bump Channel Flow Global Volume & GCL" begin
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
        topo, geom = compute_median_dual(mesh)

        # Total dual volume equals total tetrahedral cell volume.
        total_cell_vol = 0.0
        for c in 1:n_cells(mesh)
            cv = cell_vertices(mesh, c)
            x1 = node_coord(mesh, cv[1])
            x2 = node_coord(mesh, cv[2])
            x3 = node_coord(mesh, cv[3])
            x4 = node_coord(mesh, cv[4])
            total_cell_vol += abs(dot(x2 - x1, cross(x3 - x1, x4 - x1))) / 6.0
        end
        @test all(>(0.0), geom.volumes)
        @test abs(sum(geom.volumes) - total_cell_vol) / total_cell_vol < 1.0e-14

        # Closed control volume GCL holds at machine precision across all 6,803 nodes.
        gcl = compute_gcl_residuals(topo, geom)
        @test maximum(abs, gcl) < 1.0e-14

        # Outward normals on matched periodic master/slave pairs cancel exactly.
        mp = mappings[1]
        pid_m = topo.patch_id_map[mp.master_patches[1]]
        pid_s = topo.patch_id_map[mp.slave_patches[1]]
        idx_m = Dict(v => k for (k, v) in enumerate(topo.patch_nodes[pid_m]))
        idx_s = Dict(v => k for (k, v) in enumerate(topo.patch_nodes[pid_s]))

        max_cancel_err = 0.0
        for k in eachindex(mp.master_nodes)
            km = idx_m[mp.master_nodes[k]]
            ks = idx_s[mp.slave_nodes[k]]
            nm = SVector{3, Float64}(
                geom.patch_normals[pid_m][1, km],
                geom.patch_normals[pid_m][2, km],
                geom.patch_normals[pid_m][3, km]
            )
            ns = SVector{3, Float64}(
                geom.patch_normals[pid_s][1, ks],
                geom.patch_normals[pid_s][2, ks],
                geom.patch_normals[pid_s][3, ks]
            )
            max_cancel_err = max(max_cancel_err, maximum(abs, nm + ns))
        end
        @test max_cancel_err < 1.0e-14
    end
end

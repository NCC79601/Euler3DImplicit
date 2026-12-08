using Test
using Euler3DImplicit: CGNS_TETRA_4, cell_vertices, cross, dot, n_cells, n_faces, n_nodes,
                       node_coord

@inline function _tet_signed_volume(a, b, c, d)::Float64
    return dot(b - a, cross(c - a, d - a)) / 6.0
end

@testset "StarCGNSReader (bump_channel_flow)" begin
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

    @test n_nodes(mesh) == 6803
    @test n_cells(mesh) == 32319
    @test all(==(CGNS_TETRA_4), mesh.cell_types)
    @test length(mesh.cell_offsets) == n_cells(mesh) + 1
    @test mesh.cell_offsets[end] == length(mesh.cell_nodes) + 1
    @test all(idx -> 1 <= idx <= n_nodes(mesh), mesh.cell_nodes)

    # Check positive orientation & total volume of all tetrahedra.
    total_vol = 0.0
    min_vol = Inf
    for c in 1:n_cells(mesh)
        v = cell_vertices(mesh, c)
        @test length(v) == 4
        vol = _tet_signed_volume(
            node_coord(mesh, v[1]),
            node_coord(mesh, v[2]),
            node_coord(mesh, v[3]),
            node_coord(mesh, v[4])
        )
        min_vol = min(min_vol, vol)
        total_vol += vol
    end
    @test min_vol > 0.0
    @test total_vol > 0.0

    # Verify all 6 boundary patches exist and match expected face counts.
    expected_counts = Dict(
        "FlowDomain.Wall" => 2206,
        "FlowDomain.Inlet" => 228,
        "FlowDomain.Outlet" => 166,
        "FlowDomain.PeriodicLow" => 946,
        "FlowDomain.PeriodicHigh" => 946,
        "FlowDomain.Wall_bump" => 1200
    )
    @test Set(keys(mesh.patches)) == Set(keys(expected_counts))
    for (pname, expected_nf) in expected_counts
        patch = mesh.patches[pname]
        @test n_faces(patch) == expected_nf
        @test all(==(CGNS_TRI_3), patch.face_types)
        @test all(idx -> 1 <= idx <= n_nodes(mesh), patch.face_nodes)
    end
end

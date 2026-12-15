using Test
using Euler3DImplicit: compute_median_dual, match_periodic_interfaces

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) ||
    include(joinpath(@__DIR__, "..", "test_resources.jl"))

@testset "VTK Debug Export" begin
    cfg = load_config(BUMP_FLOW_CONFIG)
    mesh = read_mesh(cfg)
    mappings = match_periodic_interfaces(mesh, cfg)
    topo, geom = compute_median_dual(mesh)

    mktempdir() do tmpdir
        vol_files = export_mesh_vtk(
            joinpath(tmpdir, "bump_volume"),
            mesh,
            topo,
            geom;
            periodic_mappings = mappings
        )
        @test length(vol_files) == 1
        @test isfile(vol_files[1])
        @test filesize(vol_files[1]) > 0

        patch_files = export_patches_vtk(joinpath(tmpdir, "bump_patches"), mesh)
        @test length(patch_files) == 1
        @test isfile(patch_files[1])
        @test filesize(patch_files[1]) > 0
    end
end
